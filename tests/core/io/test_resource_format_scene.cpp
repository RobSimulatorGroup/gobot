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
#include <gobot/core/string_utils.hpp>
#include <gobot/physics/physics_scene_compiler.hpp>
#include <gobot/scene/attachment_pad_3d.hpp>
#include <gobot/scene/camera_3d.hpp>
#include <gobot/scene/collision_shape_3d.hpp>
#include <gobot/scene/deformable_body_3d.hpp>
#include <gobot/scene/joint_3d.hpp>
#include <gobot/scene/light_3d.hpp>
#include <gobot/scene/scene_command.hpp>
#include <gobot/scene/scene_descriptor.hpp>
#include <gobot/scene/scene_identity.hpp>
#include <gobot/scene/scene_tree.hpp>
#include <gobot/scene/resources/capsule_shape_3d.hpp>
#include <gobot/scene/resources/cylinder_shape_3d.hpp>
#include <gobot/scene/resources/sphere_shape_3d.hpp>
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
    ASSERT_EQ(cy->GetRadius(), static_cast<gobot::RealType>(1.1));
}

TEST_F(TestResourceFormatScene, primitive_shapes_roundtrip_preserves_real_type_precision) {
    constexpr double kCylRadius = 0.018;
    constexpr double kCylHeight = 0.019;
    constexpr double kCapRadius = 0.0123456789012345;
    constexpr double kCapHeight = 0.0987654321098765;
    constexpr double kSphRadius = 0.0314159265358979;

    auto cyl = gobot::MakeRef<gobot::CylinderShape3D>();
    cyl->SetRadius(static_cast<gobot::RealType>(kCylRadius));
    cyl->SetHeight(static_cast<gobot::RealType>(kCylHeight));

    auto cap = gobot::MakeRef<gobot::CapsuleShape3D>();
    cap->SetRadius(static_cast<gobot::RealType>(kCapRadius));
    cap->SetHeight(static_cast<gobot::RealType>(kCapHeight));

    auto sph = gobot::MakeRef<gobot::SphereShape3D>();
    sph->SetRadius(static_cast<gobot::RealType>(kSphRadius));

    USING_ENUM_BITWISE_OPERATORS;
    const auto flags = gobot::ResourceSaverFlags::ReplaceSubResourcePaths |
                       gobot::ResourceSaverFlags::ChangePath;
    ASSERT_TRUE(gobot::ResourceSaver::Save(cyl, "res://cyl_prec.jres", flags));
    ASSERT_TRUE(gobot::ResourceSaver::Save(cap, "res://cap_prec.jres", flags));
    ASSERT_TRUE(gobot::ResourceSaver::Save(sph, "res://sph_prec.jres", flags));

    auto loaded_cyl = gobot::dynamic_pointer_cast<gobot::CylinderShape3D>(
            gobot::ResourceLoader::Load("res://cyl_prec.jres"));
    auto loaded_cap = gobot::dynamic_pointer_cast<gobot::CapsuleShape3D>(
            gobot::ResourceLoader::Load("res://cap_prec.jres"));
    auto loaded_sph = gobot::dynamic_pointer_cast<gobot::SphereShape3D>(
            gobot::ResourceLoader::Load("res://sph_prec.jres"));
    ASSERT_TRUE(loaded_cyl.IsValid());
    ASSERT_TRUE(loaded_cap.IsValid());
    ASSERT_TRUE(loaded_sph.IsValid());

    if constexpr (std::is_same_v<gobot::RealType, double>) {
        // Distinguish double from float32 truncation without loose tolerances.
        EXPECT_DOUBLE_EQ(loaded_cyl->GetRadius(), kCylRadius);
        EXPECT_DOUBLE_EQ(loaded_cyl->GetHeight(), kCylHeight);
        EXPECT_DOUBLE_EQ(loaded_cap->GetRadius(), kCapRadius);
        EXPECT_DOUBLE_EQ(loaded_cap->GetHeight(), kCapHeight);
        EXPECT_DOUBLE_EQ(loaded_sph->GetRadius(), kSphRadius);

        EXPECT_NE(loaded_cyl->GetRadius(), static_cast<double>(static_cast<float>(kCylRadius)));
        EXPECT_NE(loaded_cyl->GetHeight(), static_cast<double>(static_cast<float>(kCylHeight)));
        EXPECT_NE(loaded_cap->GetRadius(), static_cast<double>(static_cast<float>(kCapRadius)));
        EXPECT_NE(loaded_cap->GetHeight(), static_cast<double>(static_cast<float>(kCapHeight)));
        EXPECT_NE(loaded_sph->GetRadius(), static_cast<double>(static_cast<float>(kSphRadius)));

        const auto cyl_json = LoadJsonFile("/tmp/test_project/cyl_prec.jres");
        const auto cap_json = LoadJsonFile("/tmp/test_project/cap_prec.jres");
        const auto sph_json = LoadJsonFile("/tmp/test_project/sph_prec.jres");
        EXPECT_DOUBLE_EQ(cyl_json["__RESOURCE__"]["radius"].get<double>(), kCylRadius);
        EXPECT_DOUBLE_EQ(cyl_json["__RESOURCE__"]["height"].get<double>(), kCylHeight);
        EXPECT_DOUBLE_EQ(cap_json["__RESOURCE__"]["radius"].get<double>(), kCapRadius);
        EXPECT_DOUBLE_EQ(cap_json["__RESOURCE__"]["height"].get<double>(), kCapHeight);
        EXPECT_DOUBLE_EQ(sph_json["__RESOURCE__"]["radius"].get<double>(), kSphRadius);
    } else {
        EXPECT_FLOAT_EQ(loaded_cyl->GetRadius(), static_cast<float>(kCylRadius));
        EXPECT_FLOAT_EQ(loaded_cyl->GetHeight(), static_cast<float>(kCylHeight));
        EXPECT_FLOAT_EQ(loaded_cap->GetRadius(), static_cast<float>(kCapRadius));
        EXPECT_FLOAT_EQ(loaded_cap->GetHeight(), static_cast<float>(kCapHeight));
        EXPECT_FLOAT_EQ(loaded_sph->GetRadius(), static_cast<float>(kSphRadius));
    }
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
    ASSERT_EQ(box_load->GetWidth(), static_cast<gobot::RealType>(1.1));
    if constexpr (std::is_same_v<gobot::RealType, double>) {
        EXPECT_NE(box_load->GetWidth(), static_cast<double>(1.1f));
    }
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
    ASSERT_EQ(box_load->GetWidth(), static_cast<gobot::RealType>(1.1));
    if constexpr (std::is_same_v<gobot::RealType, double>) {
        EXPECT_NE(box_load->GetWidth(), static_cast<double>(1.1f));
    }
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
    child_instance_root->SetSceneInstance(child_scene);
    ASSERT_TRUE(child_instance_root->SetPropertyOverride(
            gobot::NodePath("."), "position", gobot::Vector3(4.0, 5.0, 6.0)));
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
    ASSERT_EQ(saved_json["__VERSION__"], gobot::kSceneDocumentCurrentVersion);
    ASSERT_EQ(saved_json["__EXT_RESOURCES__"].size(), 1);
    EXPECT_EQ(saved_json["__EXT_RESOURCES__"][0]["__PATH__"], "res://robot_asset.jscn");
    ASSERT_EQ(saved_json["__NODES__"].size(), 2);
    EXPECT_TRUE(saved_json["__NODES__"][1].contains("instance"));
    EXPECT_TRUE(saved_json["__NODES__"][1].contains("overrides"));
    EXPECT_FALSE(saved_json["__NODES__"][1].contains("properties"));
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
    instance_root->SetSceneInstance(child_scene);
    ASSERT_TRUE(instance_root->SetPropertyOverride(
            gobot::NodePath("."), "position", gobot::Vector3(7.0, 8.0, 9.0)));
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

    EXPECT_TRUE(instance_data->properties.empty());
    bool stored_position = false;
    for (const auto& property_override : instance_data->overrides) {
        if (static_cast<std::string>(property_override.target) == "." &&
            property_override.property == "position") {
            gobot::Vector3 position = property_override.value.convert<gobot::Vector3>();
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
        "__VERSION__": 1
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
        {"__VERSION__", gobot::kSceneDocumentCurrentVersion}, {"__META_TYPE__", "SCENE"}, {"__TYPE__", "PackedScene"},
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
    "__VERSION__": 1,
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
    "__VERSION__": 1,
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
            {"__VERSION__", gobot::kSceneDocumentCurrentVersion}, {"__META_TYPE__", "SCENE"}, {"__TYPE__", "PackedScene"},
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
        "__VERSION__":1, "__META_TYPE__":"SCENE", "__TYPE__":"PackedScene",
        "__SUB_RESOURCES__":[{"__TYPE__":"SphereMesh","__ID__":"ball","radius":1}],
        "__NODES__":[{"type":"MeshInstance3D","name":"Old","parent":-1,"properties":{"mesh":"SubResource(ball)"}}]
    })json");
    Json parent = Json::parse(R"json({
        "__VERSION__":1, "__META_TYPE__":"SCENE", "__TYPE__":"PackedScene",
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
        Json document = {{"__VERSION__", kSceneDocumentCurrentVersion}, {"__META_TYPE__", "SCENE"}, {"__TYPE__", "PackedScene"}, {"__NODES__", nodes}};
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

class P14SerializerContainerProbeNode : public Node3D {
    GOBCLASS(P14SerializerContainerProbeNode, Node3D)
public:
    P14SerializerContainerProbeNode() {
        auto m0 = MakeRef<PBRMaterial3D>();
        m0->SetMetallic(static_cast<RealType>(0.25));
        auto m1 = MakeRef<PBRMaterial3D>();
        m1->SetMetallic(static_cast<RealType>(0.75));
        material_slots_ = {m0, m1};
        default_material_ = m0;
    }

    void SetFlags(const std::vector<bool>& flags) { flags_ = flags; }
    [[nodiscard]] const std::vector<bool>& GetFlags() const { return flags_; }

    void SetMaterialSlots(const std::vector<Ref<Material>>& slots) { material_slots_ = slots; }
    [[nodiscard]] const std::vector<Ref<Material>>& GetMaterialSlots() const { return material_slots_; }

    void SetDefaultMaterial(const Ref<Material>& mat) { default_material_ = mat; }
    [[nodiscard]] const Ref<Material>& GetDefaultMaterial() const { return default_material_; }

private:
    std::vector<bool> flags_{true, false, true};
    std::vector<Ref<Material>> material_slots_;
    Ref<Material> default_material_;
};

class P21LifecycleProbeNode : public Node3D {
    GOBCLASS(P21LifecycleProbeNode, Node3D)
public:
    static inline int s_constructed_count = 0;
    static inline int s_on_instantiated_count = 0;
    static inline int s_before_bulk_count = 0;
    static inline int s_after_bulk_count = 0;
    static inline bool s_last_saw_parent_on_instantiated = false;
    static inline std::string s_last_parent_name_on_instantiated;
    static inline std::vector<std::pair<std::string, std::string>> s_instantiated_parent_log;

    P21LifecycleProbeNode() {
        ++s_constructed_count;
    }

    void SetTag(const std::string& tag) { tag_ = tag; }
    const std::string& GetTag() const { return tag_; }

    void OnBeforeBulkPropertyRestore() override {
        ++before_bulk_count;
        ++s_before_bulk_count;
        Node3D::OnBeforeBulkPropertyRestore();
    }

    void OnAfterBulkPropertyRestore() override {
        ++after_bulk_count;
        ++s_after_bulk_count;
        Node3D::OnAfterBulkPropertyRestore();
    }

    void OnSceneInstantiated() override {
        ++on_instantiated_count;
        ++s_on_instantiated_count;
        s_last_saw_parent_on_instantiated = (GetParent() != nullptr);
        s_last_parent_name_on_instantiated = GetParent() != nullptr ? GetParent()->GetName() : std::string();
        s_instantiated_parent_log.emplace_back(GetName(), s_last_parent_name_on_instantiated);
        Node3D::OnSceneInstantiated();
    }

    int before_bulk_count = 0;
    int after_bulk_count = 0;
    int on_instantiated_count = 0;

private:
    std::string tag_;
};
}

GOBOT_REGISTRATION {
    Class_<MaterialMapTestResource>("MaterialMapTestResource")
            .constructor()(CtorAsRawPtr)
            .property("materials", &MaterialMapTestResource::materials);

    Class_<P14SerializerContainerProbeNode>("P14SerializerContainerProbeNode")
            .constructor()(CtorAsRawPtr)
            .property("flags",
                      &P14SerializerContainerProbeNode::GetFlags,
                      &P14SerializerContainerProbeNode::SetFlags)
            .property("material_slots",
                      &P14SerializerContainerProbeNode::GetMaterialSlots,
                      &P14SerializerContainerProbeNode::SetMaterialSlots)
            .property("default_material",
                      &P14SerializerContainerProbeNode::GetDefaultMaterial,
                      &P14SerializerContainerProbeNode::SetDefaultMaterial);

    Class_<P21LifecycleProbeNode>("P21LifecycleProbeNode")
            .constructor()(CtorAsRawPtr)
            .property("tag", &P21LifecycleProbeNode::GetTag, &P21LifecycleProbeNode::SetTag);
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

TEST_F(TestResourceFormatScene, v1_scene_and_resource_documents_load_without_modifying_disk_files) {
    using namespace gobot;

    auto read_file_bytes = [](const std::string& disk_path) {
        std::ifstream input(disk_path, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(input)),
                           std::istreambuf_iterator<char>());
    };

    const std::string material_path = "res://p02_v1_material.jres";
    const std::string scene_path = "res://p02_v1_scene.jscn";
    const std::string material_disk_path = project_settings.GlobalizePath(material_path);
    const std::string scene_disk_path = project_settings.GlobalizePath(scene_path);

    const std::string raw_material = R"({
    "__VERSION__": 1,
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
    "__VERSION__": 1,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [
        {
            "__ID__": "1_mat",
            "__PATH__": "res://p02_v1_material.jres",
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

    // Saving always writes the canonical format version (v1) for both .jscn and .jres.
    const std::string resaved_path = "res://p02_v1_scene_resaved.jscn";
    ASSERT_TRUE(ResourceSaver::Save(loaded_scene, resaved_path));
    const Json resaved_json = LoadJsonFile(project_settings.GlobalizePath(resaved_path));
    ASSERT_TRUE(resaved_json.contains("__VERSION__"));
    EXPECT_EQ(resaved_json["__VERSION__"], kSceneDocumentCurrentVersion);
    EXPECT_EQ(kSceneDocumentMinSupportedVersion, 1);
    EXPECT_EQ(kSceneDocumentCurrentVersion, 1);

    const std::string resaved_mat_path = "res://p02_v1_material_resaved.jres";
    ASSERT_TRUE(ResourceSaver::Save(loaded_mat, resaved_mat_path));
    const Json resaved_mat_json = LoadJsonFile(project_settings.GlobalizePath(resaved_mat_path));
    ASSERT_TRUE(resaved_mat_json.contains("__VERSION__"));
    EXPECT_EQ(resaved_mat_json["__VERSION__"], kSceneDocumentCurrentVersion);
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
            "-1",                   // negative
            "0",                    // zero
            "2",                    // unsupported non-v1
            "3",                    // unsupported pre-v1 dev version
            "4",                    // unsupported pre-v1 dev version
            "5",                    // unsupported pre-v1 dev version
            "6",                    // unsupported future
            "99",                   // unsupported future
            "18446744073709551615", // uint64 future overflow
            "\"1\"",                // string
            "1.0",                  // float
            "true",                 // bool true
            "false",                // bool false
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
        {
            const Json parsed = Json::parse(scene_payload);
            std::string header_error;
            EXPECT_FALSE(ValidateSceneDocumentHeader(parsed, scene_path,
                                                     kSceneDocumentMinSupportedVersion,
                                                     kSceneDocumentCurrentVersion,
                                                     nullptr, nullptr, &header_error));
            EXPECT_FALSE(header_error.empty());
        }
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
    "__VERSION__": 2,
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

    // Control check: a valid v1 scene referencing the same external resource invokes the loader.
    const std::string good_scene_path = "res://p02_good_version_loads_ext.jscn";
    const std::string good_scene_disk_path = project_settings.GlobalizePath(good_scene_path);
    {
        std::ofstream out(good_scene_disk_path, std::ios::binary | std::ios::trunc);
        out << R"JSON({
    "__VERSION__": 1,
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

    // Seed cache with valid v1 hierarchy.
    Ref<Resource> initial_world_res = ResourceLoader::Load(
            world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace);
    auto initial_world = dynamic_pointer_cast<PackedScene>(initial_world_res);
    ASSERT_TRUE(initial_world.IsValid());
    Ref<Resource> cached_child_before = ResourceCache::GetRef(child_path);
    Ref<Resource> cached_mat_before = ResourceCache::GetRef(mat_path);
    ASSERT_TRUE(cached_child_before.IsValid());
    ASSERT_TRUE(cached_mat_before.IsValid());
    ASSERT_EQ(initial_world->GetState()->GetNodeCount(), 2u);

    // Corrupt nested child scene to unsupported future version 2; Replace reload must fail cleanly
    // without polluting any cached parent/child/material resources.
    const std::string child_disk_path = project_settings.GlobalizePath(child_path);
    Json child_json = LoadJsonFile(child_disk_path);
    child_json["__VERSION__"] = 2;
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

    // Also test a fresh parent scene referencing an unsupported non-v1 .jres dependency.
    const std::string bad_mat_path = "res://p02_nested_legacy_v3_mat.jres";
    const std::string parent_with_bad_mat_path = "res://p02_parent_with_legacy_v3_mat.jscn";
    {
        std::ofstream out(project_settings.GlobalizePath(bad_mat_path), std::ios::binary | std::ios::trunc);
        out << R"({
    "__VERSION__": 3,
    "__META_TYPE__": "RESOURCE",
    "__TYPE__": "PBRMaterial3D",
    "__EXT_RESOURCES__": [],
    "__RESOURCE__": {"roughness": 0.8}
})";
    }
    {
        std::ofstream out(project_settings.GlobalizePath(parent_with_bad_mat_path), std::ios::binary | std::ios::trunc);
        out << R"JSON({
    "__VERSION__": 1,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [
        {"__ID__": "1_mat", "__PATH__": "res://p02_nested_legacy_v3_mat.jres", "__TYPE__": "PBRMaterial3D"}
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

    // Default v1 format has no active migration steps yet.
    EXPECT_EQ(kSceneDocumentMinSupportedVersion, 1);
    EXPECT_EQ(kSceneDocumentCurrentVersion, 1);
    EXPECT_TRUE(GetSceneDocumentMigrationSteps().empty());

    std::vector<std::string> execution_log;
    const std::vector<SceneDocumentMigrationStep> steps = {
            {
                    1,
                    2,
                    [&execution_log](Json& doc, SceneDocumentKind kind, const std::string&, std::string*) {
                        execution_log.push_back(kind == SceneDocumentKind::Scene ? "1->2:scene" : "1->2:resource");
                        doc["migrated_v2"] = true;
                        return true;
                    }
            },
            {
                    2,
                    3,
                    [&execution_log](Json& doc, SceneDocumentKind kind, const std::string&, std::string*) {
                        execution_log.push_back(kind == SceneDocumentKind::Scene ? "2->3:scene" : "2->3:resource");
                        doc["migrated_v3"] = doc.value("migrated_v2", false);
                        return true;
                    }
            }
    };

    // Multi-step scene migration (1 -> 2 -> 3).
    Json scene_doc = {
            {"__VERSION__", 1},
            {"__META_TYPE__", "SCENE"},
            {"__TYPE__", "PackedScene"},
            {"__NODES__", Json::array()}
    };
    const SceneDocumentMigrationResult scene_result =
            MigrateSceneDocumentWithSteps(scene_doc, "res://mock.jscn", 1, 3, steps);
    ASSERT_TRUE(scene_result.ok) << scene_result.error;
    EXPECT_TRUE(scene_result.migrated);
    EXPECT_EQ(scene_result.source_version, 1);
    EXPECT_EQ(scene_result.target_version, 3);
    EXPECT_EQ(scene_result.kind, SceneDocumentKind::Scene);
    EXPECT_EQ(scene_doc["__VERSION__"], 3);
    EXPECT_TRUE(scene_doc["migrated_v2"].get<bool>());
    EXPECT_TRUE(scene_doc["migrated_v3"].get<bool>());
    EXPECT_EQ(execution_log, (std::vector<std::string>{"1->2:scene", "2->3:scene"}));

    // Current target version is a no-op (migrated == false).
    execution_log.clear();
    const Json already_target_snapshot = scene_doc;
    const SceneDocumentMigrationResult noop_result =
            MigrateSceneDocumentWithSteps(scene_doc, "res://mock.jscn", 1, 3, steps);
    ASSERT_TRUE(noop_result.ok) << noop_result.error;
    EXPECT_FALSE(noop_result.migrated);
    EXPECT_EQ(scene_doc, already_target_snapshot);
    EXPECT_TRUE(execution_log.empty());

    // Multi-step resource (.jres) migration.
    execution_log.clear();
    Json resource_doc = {
            {"__VERSION__", 1},
            {"__META_TYPE__", "RESOURCE"},
            {"__TYPE__", "PBRMaterial3D"},
            {"__RESOURCE__", Json::object()}
    };
    const SceneDocumentMigrationResult res_result =
            MigrateSceneDocumentWithSteps(resource_doc, "res://mock.jres", 1, 3, steps);
    ASSERT_TRUE(res_result.ok) << res_result.error;
    EXPECT_TRUE(res_result.migrated);
    EXPECT_EQ(res_result.kind, SceneDocumentKind::Resource);
    EXPECT_EQ(resource_doc["__VERSION__"], 3);
    EXPECT_EQ(execution_log, (std::vector<std::string>{"1->2:resource", "2->3:resource"}));

    // Step failure must leave caller's document completely unchanged (atomic rollback).
    const std::vector<SceneDocumentMigrationStep> failing_steps = {
            steps[0],
            {
                    2,
                    3,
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
            {"__VERSION__", 1},
            {"__META_TYPE__", "SCENE"},
            {"__TYPE__", "PackedScene"}
    };
    const Json original_snapshot = intact_doc;
    const SceneDocumentMigrationResult failed_result =
            MigrateSceneDocumentWithSteps(intact_doc, "res://fail.jscn", 1, 3, failing_steps);
    EXPECT_FALSE(failed_result.ok);
    EXPECT_NE(failed_result.error.find("simulated schema error"), std::string::npos);
    EXPECT_EQ(intact_doc, original_snapshot);

    // Missing intermediate step (broken chain) must fail without mutating caller's document.
    const std::vector<SceneDocumentMigrationStep> incomplete_steps = {steps[0]};
    const SceneDocumentMigrationResult missing_step_result =
            MigrateSceneDocumentWithSteps(intact_doc, "res://missing.jscn", 1, 3, incomplete_steps);
    EXPECT_FALSE(missing_step_result.ok);
    EXPECT_NE(missing_step_result.error.find("Missing scene/resource migration step"), std::string::npos);
    EXPECT_EQ(intact_doc, original_snapshot);

    // Ambiguous steps from the same version must fail cleanly.
    const std::vector<SceneDocumentMigrationStep> ambiguous_steps = {steps[0], steps[0], steps[1]};
    const SceneDocumentMigrationResult ambiguous_result =
            MigrateSceneDocumentWithSteps(intact_doc, "res://ambiguous.jscn", 1, 3, ambiguous_steps);
    EXPECT_FALSE(ambiguous_result.ok);
    EXPECT_NE(ambiguous_result.error.find("Ambiguous"), std::string::npos);
    EXPECT_EQ(intact_doc, original_snapshot);

    // Unsupported future version (> target_version) and legacy version (< min_supported_version) must fail.
    Json future_doc = intact_doc;
    future_doc["__VERSION__"] = 4;
    const Json future_snapshot = future_doc;
    const SceneDocumentMigrationResult future_result =
            MigrateSceneDocumentWithSteps(future_doc, "res://future.jscn", 1, 3, steps);
    EXPECT_FALSE(future_result.ok);
    EXPECT_NE(future_result.error.find("future"), std::string::npos);
    EXPECT_EQ(future_doc, future_snapshot);

    Json below_min_doc = intact_doc;
    below_min_doc["__VERSION__"] = 0;
    const Json below_min_snapshot = below_min_doc;
    const SceneDocumentMigrationResult below_min_result =
            MigrateSceneDocumentWithSteps(below_min_doc, "res://legacy.jscn", 1, 3, steps);
    EXPECT_FALSE(below_min_result.ok);
    EXPECT_NE(below_min_result.error.find("legacy"), std::string::npos);
    EXPECT_EQ(below_min_doc, below_min_snapshot);
}

TEST_F(TestResourceFormatScene, p12_v4_saver_round_trips_root_and_descendant_overrides_and_expanded_mode) {
    using namespace gobot;

    const std::string asset_path = "res://p12_v4_roundtrip_asset.jscn";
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

    auto* overridden_instance = asset->Instantiate();
    ASSERT_NE(overridden_instance, nullptr);
    overridden_instance->SetSceneInstance(asset);
    ASSERT_TRUE(overridden_instance->SetPropertyOverride(NodePath("."), "drive_stiffness", 60.0));
    ASSERT_TRUE(overridden_instance->SetPropertyOverride(NodePath("Knee"), "drive_stiffness", 50.0));

    auto world = MakeRef<PackedScene>();
    ASSERT_TRUE(world->Pack(overridden_instance, PackedScene::PackMode::Authoring));
    ASSERT_EQ(world->GetState()->GetNodeData(0)->overrides.size(), 2u);
    EXPECT_TRUE(world->GetState()->GetNodeData(0)->properties.empty());

    const std::string world_path = "res://p12_v4_roundtrip_world.jscn";
    ASSERT_TRUE(ResourceSaver::Save(world, world_path));

    const Json saved_json = LoadJsonFile(project_settings.GlobalizePath(world_path));
    EXPECT_EQ(saved_json["__VERSION__"], kSceneDocumentCurrentVersion);
    ASSERT_EQ(saved_json["__NODES__"].size(), 1u);
    EXPECT_FALSE(saved_json["__NODES__"][0].contains("properties"));
    ASSERT_TRUE(saved_json["__NODES__"][0].contains("overrides"));
    EXPECT_DOUBLE_EQ(saved_json["__NODES__"][0]["overrides"]["."]["drive_stiffness"].get<double>(), 60.0);
    EXPECT_DOUBLE_EQ(saved_json["__NODES__"][0]["overrides"]["Knee"]["drive_stiffness"].get<double>(), 50.0);

    auto loaded_world = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(loaded_world.IsValid());
    Node* restored = loaded_world->Instantiate();
    ASSERT_NE(restored, nullptr);
    EXPECT_TRUE(restored->HasPropertyOverride(NodePath("."), "drive_stiffness"));
    EXPECT_TRUE(restored->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));
    EXPECT_DOUBLE_EQ(restored->Get("drive_stiffness").convert<double>(), 60.0);
    EXPECT_DOUBLE_EQ(restored->GetNodeOrNull(NodePath("Knee"))->Get("drive_stiffness").convert<double>(), 50.0);
    Object::Delete(restored);

    // ExpandInstances bakes overrides into regular node properties and saves cleanly in v4.
    auto expanded_world = MakeRef<PackedScene>();
    ASSERT_TRUE(expanded_world->Pack(overridden_instance, PackedScene::PackMode::ExpandInstances));
    Object::Delete(overridden_instance);

    const std::string expanded_path = "res://p12_v4_expanded_world.jscn";
    ASSERT_TRUE(ResourceSaver::Save(expanded_world, expanded_path));
    auto loaded_expanded = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(expanded_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(loaded_expanded.IsValid());
    Node* restored_expanded = loaded_expanded->Instantiate();
    ASSERT_NE(restored_expanded, nullptr);
    EXPECT_FALSE(restored_expanded->GetSceneInstance().IsValid());
    EXPECT_DOUBLE_EQ(restored_expanded->Get("drive_stiffness").convert<double>(), 60.0);
    EXPECT_DOUBLE_EQ(restored_expanded->GetNodeOrNull(NodePath("Knee"))->Get("drive_stiffness").convert<double>(), 50.0);
    Object::Delete(restored_expanded);
}

TEST_F(TestResourceFormatScene, p12_v4_three_instance_selective_inheritance_and_source_update_round_trip) {
    using namespace gobot;

    const std::string robot_path = "res://p12_gate1_robot.jscn";
    const std::string world_path = "res://p12_gate1_world.jscn";

    auto save_robot_asset = [&](double stiffness, double damping, const Vector3& root_pos) {
        auto* root = Object::New<Robot3D>();
        root->SetName("G1");
        root->SetPosition(root_pos);
        auto* pelvis = Object::New<Node3D>();
        pelvis->SetName("pelvis");
        root->AddChild(pelvis);
        auto* knee = Object::New<Joint3D>();
        knee->SetName("left_knee_joint");
        knee->SetDriveStiffness(stiffness);
        knee->SetDriveDamping(damping);
        pelvis->AddChild(knee);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(root));
        Object::Delete(root);
        packed->SetPath(robot_path, true);
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
    };

    save_robot_asset(100.0, 4.0, Vector3(0.0, 0.0, 0.0));
    auto robot_asset = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(robot_asset.IsValid());

    auto* world_root = Object::New<Node3D>();
    world_root->SetName("World");
    auto add_robot = [&](const char* name) -> Node* {
        Node* inst = robot_asset->Instantiate();
        EXPECT_NE(inst, nullptr);
        inst->SetName(name);
        inst->SetSceneInstance(robot_asset);
        world_root->AddChild(inst);
        return inst;
    };

    Node* robot_a = add_robot("Robot_A");
    Node* robot_b = add_robot("Robot_B");
    Node* robot_c = add_robot("Robot_C");
    const NodePath knee_path("pelvis/left_knee_joint");

    ASSERT_TRUE(robot_a->SetPropertyOverride(NodePath("."), "position", Vector3(2.0, 0.0, 0.0)));
    ASSERT_TRUE(robot_a->SetPropertyOverride(knee_path, "drive_stiffness", 80.0));
    ASSERT_TRUE(robot_b->SetPropertyOverride(NodePath("."), "position", Vector3(4.0, 0.0, 0.0)));
    ASSERT_TRUE(robot_b->SetPropertyOverride(knee_path, "drive_stiffness", 120.0));
    ASSERT_TRUE(robot_c->GetPropertyOverrides().empty());

    auto world_scene = MakeRef<PackedScene>();
    ASSERT_TRUE(world_scene->Pack(world_root));
    Object::Delete(world_root);
    ASSERT_TRUE(ResourceSaver::Save(world_scene, world_path));

    // Verify clean current-version JSON on disk (no legacy properties on instances).
    const Json world_json = LoadJsonFile(project_settings.GlobalizePath(world_path));
    EXPECT_EQ(world_json["__VERSION__"], kSceneDocumentCurrentVersion);
    ASSERT_EQ(world_json["__NODES__"].size(), 4u);
    EXPECT_FALSE(world_json["__NODES__"][1].contains("properties"));
    EXPECT_TRUE(world_json["__NODES__"][1].contains("overrides"));
    EXPECT_FALSE(world_json["__NODES__"][3].contains("properties"));
    EXPECT_FALSE(world_json["__NODES__"][3].contains("overrides"));

    // Update source robot asset on disk and reload world scene with CacheMode::Replace.
    save_robot_asset(150.0, 9.0, Vector3(0.0, 1.0, 0.0));
    auto reloaded_world = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(reloaded_world.IsValid());

    Node* restored = reloaded_world->Instantiate();
    ASSERT_NE(restored, nullptr);
    auto* a = Object::PointerCastTo<Node3D>(restored->GetNodeOrNull(NodePath("Robot_A")));
    auto* b = Object::PointerCastTo<Node3D>(restored->GetNodeOrNull(NodePath("Robot_B")));
    auto* c = Object::PointerCastTo<Node3D>(restored->GetNodeOrNull(NodePath("Robot_C")));
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    ASSERT_NE(c, nullptr);

    auto* a_knee = Object::PointerCastTo<Joint3D>(a->GetNodeOrNull(knee_path));
    auto* b_knee = Object::PointerCastTo<Joint3D>(b->GetNodeOrNull(knee_path));
    auto* c_knee = Object::PointerCastTo<Joint3D>(c->GetNodeOrNull(knee_path));
    ASSERT_NE(a_knee, nullptr);
    ASSERT_NE(b_knee, nullptr);
    ASSERT_NE(c_knee, nullptr);

    EXPECT_DOUBLE_EQ(a_knee->GetDriveStiffness(), 80.0);
    EXPECT_DOUBLE_EQ(a_knee->GetDriveDamping(), 9.0);
    EXPECT_TRUE(a->GetPosition().isApprox(Vector3(2.0, 0.0, 0.0), CMP_EPSILON));

    EXPECT_DOUBLE_EQ(b_knee->GetDriveStiffness(), 120.0);
    EXPECT_DOUBLE_EQ(b_knee->GetDriveDamping(), 9.0);
    EXPECT_TRUE(b->GetPosition().isApprox(Vector3(4.0, 0.0, 0.0), CMP_EPSILON));

    EXPECT_DOUBLE_EQ(c_knee->GetDriveStiffness(), 150.0);
    EXPECT_DOUBLE_EQ(c_knee->GetDriveDamping(), 9.0);
    EXPECT_TRUE(c->GetPosition().isApprox(Vector3(0.0, 1.0, 0.0), CMP_EPSILON));

    Object::Delete(restored);
}

TEST_F(TestResourceFormatScene, p12_v4_equal_to_source_override_survives_disk_reload_and_source_update) {
    using namespace gobot;

    const std::string robot_path = "res://p12_gate2_robot.jscn";
    const std::string world_path = "res://p12_gate2_world.jscn";

    auto save_robot = [&](double stiffness) {
        auto* root = Object::New<Node3D>();
        root->SetName("Robot");
        auto* knee = Object::New<Joint3D>();
        knee->SetName("Knee");
        knee->SetDriveStiffness(stiffness);
        root->AddChild(knee);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(root));
        Object::Delete(root);
        packed->SetPath(robot_path, true);
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
    };

    save_robot(100.0);
    auto robot_asset = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(robot_asset.IsValid());

    auto* world_root = Object::New<Node3D>();
    world_root->SetName("World");
    Node* robot_a = robot_asset->Instantiate();
    Node* robot_b = robot_asset->Instantiate();
    ASSERT_NE(robot_a, nullptr);
    ASSERT_NE(robot_b, nullptr);
    robot_a->SetName("Robot_A");
    robot_b->SetName("Robot_B");
    robot_a->SetSceneInstance(robot_asset);
    robot_b->SetSceneInstance(robot_asset);
    world_root->AddChild(robot_a);
    world_root->AddChild(robot_b);

    // Explicitly author 100.0 on Robot_A when source is already 100.0.
    ASSERT_TRUE(robot_a->SetPropertyOverride(NodePath("Knee"), "drive_stiffness", 100.0));
    EXPECT_TRUE(robot_a->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));
    EXPECT_FALSE(robot_b->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));

    auto world_scene = MakeRef<PackedScene>();
    ASSERT_TRUE(world_scene->Pack(world_root));
    Object::Delete(world_root);
    ASSERT_TRUE(ResourceSaver::Save(world_scene, world_path));

    // Update source robot to 120.0 and reload world from disk.
    save_robot(120.0);
    auto reloaded_world = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(reloaded_world.IsValid());

    Node* restored = reloaded_world->Instantiate();
    ASSERT_NE(restored, nullptr);
    Node* a = restored->GetNodeOrNull(NodePath("Robot_A"));
    Node* b = restored->GetNodeOrNull(NodePath("Robot_B"));
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    EXPECT_TRUE(a->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));
    EXPECT_FALSE(b->HasPropertyOverride(NodePath("Knee"), "drive_stiffness"));
    EXPECT_DOUBLE_EQ(a->GetNodeOrNull(NodePath("Knee"))->Get("drive_stiffness").convert<double>(), 100.0);
    EXPECT_DOUBLE_EQ(b->GetNodeOrNull(NodePath("Knee"))->Get("drive_stiffness").convert<double>(), 120.0);
    Object::Delete(restored);
}

TEST_F(TestResourceFormatScene, p12_v4_resource_overrides_round_trip_external_and_sub_resources_with_isolation) {
    using namespace gobot;

    const std::string ext_mat_path = "res://p12_gate4_override_mat.jres";
    const std::string default_mat_path = "res://p12_gate4_default_mat.jres";
    const std::string robot_path = "res://p12_gate4_robot.jscn";
    const std::string world_path = "res://p12_gate4_world.jscn";

    auto default_mat = MakeRef<PBRMaterial3D>();
    default_mat->SetRoughness(0.8f);
    default_mat->SetPath(default_mat_path, true);
    ASSERT_TRUE(ResourceSaver::Save(default_mat, default_mat_path));

    auto override_mat = MakeRef<PBRMaterial3D>();
    override_mat->SetRoughness(0.15f);
    override_mat->SetPath(ext_mat_path, true);
    ASSERT_TRUE(ResourceSaver::Save(override_mat, ext_mat_path));

    auto* robot_src = Object::New<Node3D>();
    robot_src->SetName("Robot");
    auto* visual = Object::New<MeshInstance3D>();
    visual->SetName("Visual");
    visual->SetMaterial(default_mat);
    robot_src->AddChild(visual);
    auto* knee = Object::New<Joint3D>();
    knee->SetName("Knee");
    robot_src->AddChild(knee);

    auto robot_asset = MakeRef<PackedScene>();
    ASSERT_TRUE(robot_asset->Pack(robot_src));
    Object::Delete(robot_src);
    robot_asset->SetPath(robot_path, true);
    ASSERT_TRUE(ResourceSaver::Save(robot_asset, robot_path));

    auto* world_root = Object::New<Node3D>();
    world_root->SetName("World");
    Node* robot_a = robot_asset->Instantiate();
    Node* robot_b = robot_asset->Instantiate();
    Node* robot_c = robot_asset->Instantiate();
    ASSERT_NE(robot_a, nullptr);
    ASSERT_NE(robot_b, nullptr);
    ASSERT_NE(robot_c, nullptr);
    robot_a->SetName("Robot_A");
    robot_b->SetName("Robot_B");
    robot_c->SetName("Robot_C");
    robot_a->SetSceneInstance(robot_asset);
    robot_b->SetSceneInstance(robot_asset);
    robot_c->SetSceneInstance(robot_asset);
    world_root->AddChild(robot_a);
    world_root->AddChild(robot_b);
    world_root->AddChild(robot_c);

    // Override external .jres material and built-in JointActuatorConfig on Robot_A, and null material on Robot_C.
    auto custom_actuator = MakeRef<JointActuatorConfig>();
    custom_actuator->SetStrengthScale(2.5);
    custom_actuator->SetCommandDelaySteps(3);
    ASSERT_TRUE(robot_a->SetPropertyOverride(NodePath("Visual"), "material", Variant(Ref<Material>(override_mat))));
    ASSERT_TRUE(robot_a->SetPropertyOverride(NodePath("Knee"), "actuator_config", Variant(custom_actuator)));
    ASSERT_TRUE(robot_c->SetPropertyOverride(NodePath("Visual"), "material", Variant(Ref<Material>())));

    auto world_scene = MakeRef<PackedScene>();
    ASSERT_TRUE(world_scene->Pack(world_root));
    Object::Delete(world_root);
    ASSERT_TRUE(ResourceSaver::Save(world_scene, world_path));

    const Json saved_json = LoadJsonFile(project_settings.GlobalizePath(world_path));
    bool found_ext_mat = false;
    for (const auto& ext : saved_json["__EXT_RESOURCES__"]) {
        if (ext["__PATH__"] == ext_mat_path) {
            found_ext_mat = true;
        }
    }
    EXPECT_TRUE(found_ext_mat);
    ASSERT_TRUE(saved_json.contains("__SUB_RESOURCES__"));
    bool found_sub_actuator = false;
    for (const auto& sub : saved_json["__SUB_RESOURCES__"]) {
        if (sub["__TYPE__"] == "JointActuatorConfig") {
            found_sub_actuator = true;
        }
    }
    EXPECT_TRUE(found_sub_actuator);

    // Cold reload and verify isolation across Robot_A, Robot_B, Robot_C.
    auto loaded_world = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(loaded_world.IsValid());
    Node* restored = loaded_world->Instantiate();
    ASSERT_NE(restored, nullptr);

    auto* a_vis = Object::PointerCastTo<MeshInstance3D>(restored->GetNodeOrNull(NodePath("Robot_A/Visual")));
    auto* a_knee = Object::PointerCastTo<Joint3D>(restored->GetNodeOrNull(NodePath("Robot_A/Knee")));
    auto* b_vis = Object::PointerCastTo<MeshInstance3D>(restored->GetNodeOrNull(NodePath("Robot_B/Visual")));
    auto* b_knee = Object::PointerCastTo<Joint3D>(restored->GetNodeOrNull(NodePath("Robot_B/Knee")));
    auto* c_vis = Object::PointerCastTo<MeshInstance3D>(restored->GetNodeOrNull(NodePath("Robot_C/Visual")));
    ASSERT_NE(a_vis, nullptr);
    ASSERT_NE(a_knee, nullptr);
    ASSERT_NE(b_vis, nullptr);
    ASSERT_NE(b_knee, nullptr);
    ASSERT_NE(c_vis, nullptr);

    auto a_mat = dynamic_pointer_cast<PBRMaterial3D>(a_vis->GetMaterial());
    auto b_mat = dynamic_pointer_cast<PBRMaterial3D>(b_vis->GetMaterial());
    ASSERT_TRUE(a_mat.IsValid());
    ASSERT_TRUE(b_mat.IsValid());
    EXPECT_FLOAT_EQ(a_mat->GetRoughness(), 0.15f);
    EXPECT_FLOAT_EQ(b_mat->GetRoughness(), 0.8f);
    EXPECT_FALSE(c_vis->GetMaterial().IsValid());

    ASSERT_TRUE(a_knee->GetActuatorConfig().IsValid());
    EXPECT_DOUBLE_EQ(a_knee->GetActuatorConfig()->GetStrengthScale(), 2.5);
    EXPECT_EQ(a_knee->GetActuatorConfig()->GetCommandDelaySteps(), 3);
    EXPECT_FALSE(b_knee->GetActuatorConfig().IsValid());

    Object::Delete(restored);
}

TEST_F(TestResourceFormatScene, p12_v4_nested_prefab_overrides_owned_by_outermost_round_trip_on_disk) {
    using namespace gobot;

    const std::string gripper_path = "res://p12_gate5_gripper.jscn";
    const std::string robot_path = "res://p12_gate5_robot.jscn";
    const std::string world_path = "res://p12_gate5_world.jscn";

    auto save_gripper = [&](double stiffness, double damping) {
        auto* root = Object::New<Node3D>();
        root->SetName("Gripper");
        auto* finger = Object::New<Joint3D>();
        finger->SetName("finger_joint");
        finger->SetDriveStiffness(stiffness);
        finger->SetDriveDamping(damping);
        root->AddChild(finger);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(root));
        Object::Delete(root);
        packed->SetPath(gripper_path, true);
        ASSERT_TRUE(ResourceSaver::Save(packed, gripper_path));
    };

    save_gripper(30.0, 2.0);
    auto gripper_asset = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(gripper_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(gripper_asset.IsValid());

    // Middle prefab: Robot -> arm -> Hand (instance of gripper.jscn with stiffness override 50).
    auto* robot_root = Object::New<Node3D>();
    robot_root->SetName("Robot");
    auto* arm = Object::New<Node3D>();
    arm->SetName("arm");
    robot_root->AddChild(arm);
    Node* hand = gripper_asset->Instantiate();
    ASSERT_NE(hand, nullptr);
    hand->SetName("Hand");
    hand->SetSceneInstance(gripper_asset);
    arm->AddChild(hand);
    ASSERT_TRUE(hand->SetPropertyOverride(NodePath("finger_joint"), "drive_stiffness", 50.0));

    auto robot_asset = MakeRef<PackedScene>();
    ASSERT_TRUE(robot_asset->Pack(robot_root));
    Object::Delete(robot_root);
    robot_asset->SetPath(robot_path, true);
    ASSERT_TRUE(ResourceSaver::Save(robot_asset, robot_path));

    // Outer world: World -> Robot_A (instance of robot.jscn) overrides arm/Hand/finger_joint stiffness -> 85.
    auto* world_root = Object::New<Node3D>();
    world_root->SetName("World");
    Node* robot_a = robot_asset->Instantiate();
    ASSERT_NE(robot_a, nullptr);
    robot_a->SetName("Robot_A");
    robot_a->SetSceneInstance(robot_asset);
    world_root->AddChild(robot_a);

    Node* finger_in_world = robot_a->GetNodeOrNull(NodePath("arm/Hand/finger_joint"));
    ASSERT_NE(finger_in_world, nullptr);
    const auto resolved = Node::ResolvePropertyOverrideTarget(finger_in_world, world_root);
    ASSERT_TRUE(resolved.IsValid());
    EXPECT_EQ(resolved.instance_root, robot_a);
    EXPECT_EQ(static_cast<std::string>(resolved.target_path), "arm/Hand/finger_joint");
    ASSERT_TRUE(resolved.instance_root->SetPropertyOverride(resolved.target_path, "drive_stiffness", 85.0));

    auto world_scene = MakeRef<PackedScene>();
    ASSERT_TRUE(world_scene->Pack(world_root));
    Object::Delete(world_root);
    ASSERT_TRUE(ResourceSaver::Save(world_scene, world_path));

    // Update innermost gripper damping 2.0 -> 7.5 and reload world from disk.
    save_gripper(30.0, 7.5);
    auto reloaded_world = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(reloaded_world.IsValid());
    Node* restored = reloaded_world->Instantiate();
    ASSERT_NE(restored, nullptr);
    Node* restored_robot = restored->GetNodeOrNull(NodePath("Robot_A"));
    ASSERT_NE(restored_robot, nullptr);
    auto* restored_finger = Object::PointerCastTo<Joint3D>(
            restored_robot->GetNodeOrNull(NodePath("arm/Hand/finger_joint")));
    ASSERT_NE(restored_finger, nullptr);

    EXPECT_TRUE(restored_robot->HasPropertyOverride(NodePath("arm/Hand/finger_joint"), "drive_stiffness"));
    EXPECT_DOUBLE_EQ(restored_finger->GetDriveStiffness(), 85.0);
    EXPECT_DOUBLE_EQ(restored_finger->GetDriveDamping(), 7.5);

    // Reverting World's override restores Robot prefab's inherited 50.0 (not Gripper's 30.0).
    ASSERT_TRUE(restored_robot->ClearPropertyOverride(NodePath("arm/Hand/finger_joint"), "drive_stiffness"));
    EXPECT_DOUBLE_EQ(restored_finger->GetDriveStiffness(), 50.0);
    Object::Delete(restored);
}

TEST_F(TestResourceFormatScene, p12_v4_dangling_overrides_preserve_data_across_disk_save_load_and_auto_heal) {
    using namespace gobot;

    const std::string mat_path = "res://p12_gate7_mat.jres";
    const std::string robot_path = "res://p12_gate7_robot.jscn";
    const std::string world_path = "res://p12_gate7_world.jscn";
    const std::string resaved_world_path = "res://p12_gate7_world_resaved.jscn";

    auto mat = MakeRef<PBRMaterial3D>();
    mat->SetRoughness(0.22f);
    mat->SetPath(mat_path, true);
    ASSERT_TRUE(ResourceSaver::Save(mat, mat_path));

    auto save_original_robot = [&]() {
        auto* root = Object::New<Node3D>();
        root->SetName("Robot");
        auto* pelvis = Object::New<Node3D>();
        pelvis->SetName("pelvis");
        root->AddChild(pelvis);
        auto* knee = Object::New<Joint3D>();
        knee->SetName("left_knee_joint");
        knee->SetDriveStiffness(100.0);
        pelvis->AddChild(knee);
        auto* visual = Object::New<MeshInstance3D>();
        visual->SetName("visual");
        pelvis->AddChild(visual);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(root));
        Object::Delete(root);
        packed->SetPath(robot_path, true);
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
    };

    save_original_robot();
    auto robot_asset = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(robot_asset.IsValid());

    auto* world_root = Object::New<Node3D>();
    world_root->SetName("World");
    Node* robot_a = robot_asset->Instantiate();
    ASSERT_NE(robot_a, nullptr);
    robot_a->SetName("Robot_A");
    robot_a->SetSceneInstance(robot_asset);
    world_root->AddChild(robot_a);
    ASSERT_TRUE(robot_a->SetPropertyOverride(NodePath("pelvis/left_knee_joint"), "drive_stiffness", 80.0));
    ASSERT_TRUE(robot_a->SetPropertyOverride(NodePath("pelvis/visual"), "material", Variant(Ref<Material>(mat))));

    auto world_scene = MakeRef<PackedScene>();
    ASSERT_TRUE(world_scene->Pack(world_root));
    Object::Delete(world_root);
    ASSERT_TRUE(ResourceSaver::Save(world_scene, world_path));

    // Restructure source robot on disk: reparent & rename left_knee_joint -> upper_leg/knee_v2 and drop visual.
    {
        auto* root = Object::New<Node3D>();
        root->SetName("Robot");
        auto* pelvis = Object::New<Node3D>();
        pelvis->SetName("pelvis");
        root->AddChild(pelvis);
        auto* upper_leg = Object::New<Node3D>();
        upper_leg->SetName("upper_leg");
        pelvis->AddChild(upper_leg);
        auto* knee_v2 = Object::New<Joint3D>();
        knee_v2->SetName("knee_v2");
        knee_v2->SetDriveStiffness(100.0);
        upper_leg->AddChild(knee_v2);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(root));
        Object::Delete(root);
        packed->SetPath(robot_path, true);
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
    }

    // Reloading world must succeed, never heuristically rebind knee_v2, and preserve both unresolved overrides.
    auto reloaded_dangling = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(reloaded_dangling.IsValid());
    Node* dangling_world = reloaded_dangling->Instantiate();
    ASSERT_NE(dangling_world, nullptr);
    Node* dangling_robot = dangling_world->GetNodeOrNull(NodePath("Robot_A"));
    ASSERT_NE(dangling_robot, nullptr);
    auto* knee_v2_node = Object::PointerCastTo<Joint3D>(
            dangling_robot->GetNodeOrNull(NodePath("pelvis/upper_leg/knee_v2")));
    ASSERT_NE(knee_v2_node, nullptr);
    EXPECT_DOUBLE_EQ(knee_v2_node->GetDriveStiffness(), 100.0);
    EXPECT_TRUE(dangling_robot->HasPropertyOverride(NodePath("pelvis/left_knee_joint"), "drive_stiffness"));
    EXPECT_TRUE(dangling_robot->HasPropertyOverride(NodePath("pelvis/visual"), "material"));

    // Re-saving while dangling must preserve both raw JSON and resource override losslessly on disk.
    auto resaved_scene = MakeRef<PackedScene>();
    ASSERT_TRUE(resaved_scene->Pack(dangling_world));
    ASSERT_TRUE(ResourceSaver::Save(resaved_scene, resaved_world_path));

    const Json resaved_json = LoadJsonFile(project_settings.GlobalizePath(resaved_world_path));
    EXPECT_DOUBLE_EQ(
            resaved_json["__NODES__"][1]["overrides"]["pelvis/left_knee_joint"]["drive_stiffness"].get<double>(),
            80.0);
    EXPECT_TRUE(resaved_json["__NODES__"][1]["overrides"]["pelvis/visual"]["material"].is_string());

    // Explicit clearing removes a dangling override cleanly.
    EXPECT_TRUE(dangling_robot->ClearPropertyOverride(NodePath("pelvis/left_knee_joint"), "drive_stiffness"));
    EXPECT_FALSE(dangling_robot->HasPropertyOverride(NodePath("pelvis/left_knee_joint"), "drive_stiffness"));
    Object::Delete(dangling_world);

    // Restoring original robot hierarchy lets resaved_world_path auto-heal cleanly on reload!
    save_original_robot();
    auto healed_world_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(resaved_world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(healed_world_scene.IsValid());
    Node* healed_world = healed_world_scene->Instantiate();
    ASSERT_NE(healed_world, nullptr);
    auto* healed_knee = Object::PointerCastTo<Joint3D>(
            healed_world->GetNodeOrNull(NodePath("Robot_A/pelvis/left_knee_joint")));
    auto* healed_visual = Object::PointerCastTo<MeshInstance3D>(
            healed_world->GetNodeOrNull(NodePath("Robot_A/pelvis/visual")));
    ASSERT_NE(healed_knee, nullptr);
    ASSERT_NE(healed_visual, nullptr);
    EXPECT_DOUBLE_EQ(healed_knee->GetDriveStiffness(), 80.0);
    auto healed_mat = dynamic_pointer_cast<PBRMaterial3D>(healed_visual->GetMaterial());
    ASSERT_TRUE(healed_mat.IsValid());
    EXPECT_FLOAT_EQ(healed_mat->GetRoughness(), 0.22f);
    Object::Delete(healed_world);
}

TEST_F(TestResourceFormatScene, p12_v1_instance_root_overrides_survive_source_update_and_reject_legacy_v3) {
    using namespace gobot;

    const std::string asset_path = "res://p12_v1_inst_asset.jscn";
    const std::string world_v3_path = "res://p12_v3_rejected_world.jscn";
    const std::string world_v1_path = "res://p12_v1_inst_world.jscn";
    const std::string world_v3_disk = project_settings.GlobalizePath(world_v3_path);
    const std::string world_v1_disk = project_settings.GlobalizePath(world_v1_path);

    auto original_mesh = MakeRef<ArrayMesh>();
    original_mesh->SetPath("res://p12_v1_inst_mesh.stl", true);
    auto red_mat = MakeRef<PBRMaterial3D>();
    red_mat->SetRoughness(0.9f);
    original_mesh->SetMaterial(red_mat);

    auto save_asset = [&](const Vector3& pos) {
        auto* src = Object::New<MeshInstance3D>();
        src->SetName("Asset");
        src->SetPosition(pos);
        src->SetVisible(true);
        src->SetMesh(original_mesh);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(src));
        Object::Delete(src);
        packed->SetPath(asset_path, true);
        ASSERT_TRUE(ResourceSaver::Save(packed, asset_path));
    };
    save_asset(Vector3(0.0, 0.0, 0.0));

    // Legacy v3 document is strictly rejected by the v1 loader without mutating disk bytes.
    const std::string raw_v3_world = R"JSON({
    "__VERSION__": 3,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [
        {
            "__ID__": "1_asset",
            "__PATH__": "res://p12_v1_inst_asset.jscn",
            "__TYPE__": "PackedScene"
        }
    ],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        {"name": "World", "parent": -1, "properties": {}, "type": "Node3D"},
        {"instance": "ExtResource(1_asset)", "name": "VisualInst", "parent": 0, "properties": {"visible": false}, "type": "MeshInstance3D"}
    ]
}
)JSON";
    {
        std::ofstream out(world_v3_disk, std::ios::binary | std::ios::trunc);
        out << raw_v3_world;
    }
    EXPECT_FALSE(ResourceLoader::Load(
            world_v3_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore).IsValid());
    {
        std::ifstream in(world_v3_disk, std::ios::binary);
        const std::string disk_bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        EXPECT_EQ(disk_bytes, raw_v3_world);
    }

    // Canonical v1 document pins root overrides across source updates and protects non-overridable mesh_material.
    const std::string raw_v1_world = R"JSON({
    "__VERSION__": 1,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [
        {
            "__ID__": "1_asset",
            "__PATH__": "res://p12_v1_inst_asset.jscn",
            "__TYPE__": "PackedScene"
        }
    ],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        {
            "name": "World",
            "parent": -1,
            "properties": {},
            "type": "Node3D"
        },
        {
            "instance": "ExtResource(1_asset)",
            "name": "VisualInst",
            "parent": 0,
            "overrides": {
                ".": {
                    "position": {
                        "matrix_data": {
                            "cols": 1,
                            "rows": 3,
                            "storage": [3.0, 4.0, 5.0]
                        }
                    },
                    "visible": false
                }
            },
            "type": "MeshInstance3D"
        }
    ]
}
)JSON";
    {
        std::ofstream out(world_v1_disk, std::ios::binary | std::ios::trunc);
        out << raw_v1_world;
    }

    auto loaded_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_v1_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(loaded_scene.IsValid());

    save_asset(Vector3(99.0, 0.0, 0.0));
    auto reloaded = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_v1_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(reloaded.IsValid());
    Node* world = reloaded->Instantiate();
    ASSERT_NE(world, nullptr);
    auto* inst = Object::PointerCastTo<MeshInstance3D>(world->GetNodeOrNull(NodePath("VisualInst")));
    ASSERT_NE(inst, nullptr);
    EXPECT_TRUE(inst->GetPosition().isApprox(Vector3(3.0, 4.0, 5.0), CMP_EPSILON));
    EXPECT_FALSE(inst->IsVisible());
    EXPECT_TRUE(inst->HasPropertyOverride(NodePath("."), "position"));
    EXPECT_TRUE(inst->HasPropertyOverride(NodePath("."), "visible"));
    EXPECT_FALSE(inst->HasPropertyOverride(NodePath("."), "mesh_material"));
    auto shared_mat = dynamic_pointer_cast<PBRMaterial3D>(original_mesh->GetMaterial());
    ASSERT_TRUE(shared_mat.IsValid());
    EXPECT_FLOAT_EQ(shared_mat->GetRoughness(), 0.9f);
    Object::Delete(world);
}

TEST_F(TestResourceFormatScene, p12e_dangling_string_resource_syntax_and_rejected_override_disk_round_trip) {
    using namespace gobot;

    const std::string asset_path = "res://p12e_dangling_str_robot.jscn";
    const std::string mat_path = "res://p12e_dangling_str_mat.jres";
    const std::string world_path = "res://p12e_dangling_str_world.jscn";
    const std::string resaved_path = "res://p12e_dangling_str_world_resaved.jscn";
    const std::string rejected_world_path = "res://p12e_rejected_override_world.jscn";

    auto ext_mat = MakeRef<PBRMaterial3D>();
    ext_mat->SetRoughness(0.22f);
    ext_mat->SetPath(mat_path, true);
    ASSERT_TRUE(ResourceSaver::Save(ext_mat, mat_path));

    auto save_robot_asset = [&](const std::string& left_name,
                                const std::string& right_name,
                                const std::string& visual_name) {
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        auto* left = Object::New<Joint3D>();
        left->SetName(left_name);
        left->SetDriveStiffness(100.0);
        robot->AddChild(left);
        auto* right = Object::New<Joint3D>();
        right->SetName(right_name);
        right->SetDriveStiffness(200.0);
        robot->AddChild(right);
        auto* visual = Object::New<MeshInstance3D>();
        visual->SetName(visual_name);
        robot->AddChild(visual);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        Object::Delete(robot);
        packed->SetPath(asset_path, true);
        ASSERT_TRUE(ResourceSaver::Save(packed, asset_path));
    };

    save_robot_asset("Left", "Right", "Visual");

    auto loaded_robot = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(asset_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(loaded_robot.IsValid());

    auto* world = Object::New<Node3D>();
    world->SetName("World");
    Node* robot_inst = loaded_robot->Instantiate();
    ASSERT_NE(robot_inst, nullptr);
    robot_inst->SetName("Robot");
    robot_inst->SetSceneInstance(loaded_robot);
    world->AddChild(robot_inst);

    // Author plain string properties that look like ExtResource(...)/SubResource(...) alongside a real resource override.
    ASSERT_TRUE(robot_inst->SetPropertyOverride(
            NodePath("Left"), "semantic_label", Variant(std::string("ExtResource(calibration)"))));
    ASSERT_TRUE(robot_inst->SetPropertyOverride(
            NodePath("Right"), "semantic_label", Variant(std::string("SubResource(calibration_sub)"))));
    ASSERT_TRUE(robot_inst->SetPropertyOverride(
            NodePath("Visual"), "material", Variant(Ref<Material>(ext_mat))));

    auto packed_world = MakeRef<PackedScene>();
    ASSERT_TRUE(packed_world->Pack(world));
    Object::Delete(world);
    ASSERT_TRUE(ResourceSaver::Save(packed_world, world_path));

    // Rename all three source nodes so all three overrides become dangling on disk.
    save_robot_asset("LeftRenamed", "RightRenamed", "VisualRenamed");

    // Loading the world scene MUST succeed instead of failing on fake ExtResource(calibration)!
    auto dangling_world_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(dangling_world_scene.IsValid());

    Node* dangling_world = dangling_world_scene->Instantiate();
    ASSERT_NE(dangling_world, nullptr);
    Node* dangling_robot = dangling_world->GetNodeOrNull(NodePath("Robot"));
    ASSERT_NE(dangling_robot, nullptr);

    PropertyOverride record;
    ASSERT_TRUE(dangling_robot->TryGetPropertyOverrideRecord(NodePath("Left"), "semantic_label", &record));
    EXPECT_EQ(record.status, PropertyOverrideStatus::Unresolved);
    ASSERT_TRUE(record.raw_json.has_value());
    EXPECT_EQ(record.raw_json->get<std::string>(), "ExtResource(calibration)");

    ASSERT_TRUE(dangling_robot->TryGetPropertyOverrideRecord(NodePath("Right"), "semantic_label", &record));
    EXPECT_EQ(record.status, PropertyOverrideStatus::Unresolved);
    ASSERT_TRUE(record.raw_json.has_value());
    EXPECT_EQ(record.raw_json->get<std::string>(), "SubResource(calibration_sub)");

    ASSERT_TRUE(dangling_robot->TryGetPropertyOverrideRecord(NodePath("Visual"), "material", &record));
    EXPECT_EQ(record.status, PropertyOverrideStatus::Unresolved);
    EXPECT_TRUE(record.value.is_valid());

    // Re-saving preserves both literal string raw_json records AND the real external material reference.
    auto resaved_scene = MakeRef<PackedScene>();
    ASSERT_TRUE(resaved_scene->Pack(dangling_world));
    Object::Delete(dangling_world);
    ASSERT_TRUE(ResourceSaver::Save(resaved_scene, resaved_path));

    // Restore original node names in source asset and reload -> all three auto-heal to Applied!
    save_robot_asset("Left", "Right", "Visual");
    auto healed_world_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(resaved_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(healed_world_scene.IsValid());
    Node* healed_world = healed_world_scene->Instantiate();
    ASSERT_NE(healed_world, nullptr);
    Node* healed_robot = healed_world->GetNodeOrNull(NodePath("Robot"));
    ASSERT_NE(healed_robot, nullptr);
    EXPECT_EQ(healed_robot->GetNodeOrNull(NodePath("Left"))->GetSemanticLabel(), "ExtResource(calibration)");
    EXPECT_EQ(healed_robot->GetNodeOrNull(NodePath("Right"))->GetSemanticLabel(), "SubResource(calibration_sub)");
    auto* healed_vis = Object::PointerCastTo<MeshInstance3D>(healed_robot->GetNodeOrNull(NodePath("Visual")));
    ASSERT_NE(healed_vis, nullptr);
    auto healed_mat = dynamic_pointer_cast<PBRMaterial3D>(healed_vis->GetMaterial());
    ASSERT_TRUE(healed_mat.IsValid());
    EXPECT_FLOAT_EQ(healed_mat->GetRoughness(), 0.22f);
    ASSERT_TRUE(healed_robot->TryGetPropertyOverrideRecord(NodePath("Left"), "semantic_label", &record));
    EXPECT_EQ(record.status, PropertyOverrideStatus::Applied);
    Object::Delete(healed_world);

    // Historical v4 scene on disk containing a rejected numeric override (-5.0) loads cleanly as Rejected.
    const std::string raw_rejected_v4 = R"JSON({
    "__VERSION__": 1,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [
        {
            "__ID__": "1_robot",
            "__PATH__": "res://p12e_dangling_str_robot.jscn",
            "__TYPE__": "PackedScene"
        }
    ],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        {
            "name": "World",
            "parent": -1,
            "properties": {},
            "type": "Node3D"
        },
        {
            "instance": "ExtResource(1_robot)",
            "name": "Robot",
            "overrides": {
                "Left": {
                    "drive_stiffness": -5.0
                }
            },
            "parent": 0,
            "type": "Node3D"
        }
    ]
}
)JSON";
    {
        std::ofstream out(project_settings.GlobalizePath(rejected_world_path),
                          std::ios::binary | std::ios::trunc);
        out << raw_rejected_v4;
    }

    auto rejected_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(rejected_world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(rejected_scene.IsValid());
    EXPECT_DOUBLE_EQ(
            rejected_scene->GetInheritedProperty(NodePath("Robot/Left"), "drive_stiffness").convert<double>(),
            100.0);

    Node* rejected_world = rejected_scene->Instantiate();
    ASSERT_NE(rejected_world, nullptr);
    Node* rejected_robot = rejected_world->GetNodeOrNull(NodePath("Robot"));
    ASSERT_NE(rejected_robot, nullptr);
    auto* rejected_left = Object::PointerCastTo<Joint3D>(rejected_robot->GetNodeOrNull(NodePath("Left")));
    ASSERT_NE(rejected_left, nullptr);
    EXPECT_DOUBLE_EQ(rejected_left->GetDriveStiffness(), 100.0);
    ASSERT_TRUE(rejected_robot->TryGetPropertyOverrideRecord(NodePath("Left"), "drive_stiffness", &record));
    EXPECT_EQ(record.status, PropertyOverrideStatus::Rejected);
    EXPECT_DOUBLE_EQ(record.value.convert<double>(), -5.0);
    Object::Delete(rejected_world);
}

TEST_F(TestResourceFormatScene, p12f_dangling_string_colliding_with_real_resource_id_and_v3_motion_migration) {
    using namespace gobot;

    const std::string asset_path = "res://p12f_collision_robot.jscn";
    const std::string mat_path = "res://p12f_collision_mat.jres";
    const std::string hand_world_path = "res://p12f_collision_hand_world.jscn";
    const std::string hand_resaved_path = "res://p12f_collision_hand_resaved.jscn";
    const std::string saved_world_path = "res://p12f_collision_saved_world.jscn";
    const std::string saved_resaved_path = "res://p12f_collision_saved_resaved.jscn";
    const std::string v3_motion_path = "res://p12f_v3_legacy_motion.jscn";

    auto ext_mat = MakeRef<PBRMaterial3D>();
    ext_mat->SetRoughness(0.31f);
    ext_mat->SetPath(mat_path, true);
    ASSERT_TRUE(ResourceSaver::Save(ext_mat, mat_path));

    auto save_robot = [&](const std::string& left_name, const std::string& visual_name) {
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        auto* left = Object::New<Joint3D>();
        left->SetName(left_name);
        left->SetDriveStiffness(100.0);
        robot->AddChild(left);
        auto* visual = Object::New<MeshInstance3D>();
        visual->SetName(visual_name);
        robot->AddChild(visual);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        Object::Delete(robot);
        packed->SetPath(asset_path, true);
        ASSERT_TRUE(ResourceSaver::Save(packed, asset_path));
    };

    // 1. Hand-crafted v4 JSON (no override_types) where a dangling plain string collides with real ExtResource(1_asset).
    save_robot("Left_v2", "Visual");
    {
        const std::string hand_json = R"JSON({
    "__VERSION__": 1,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [
        {
            "__ID__": "1_asset",
            "__PATH__": "res://p12f_collision_robot.jscn",
            "__TYPE__": "PackedScene"
        }
    ],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        {
            "name": "World",
            "parent": -1,
            "properties": {},
            "type": "Node3D"
        },
        {
            "instance": "ExtResource(1_asset)",
            "name": "Robot",
            "overrides": {
                "Left": {
                    "semantic_label": "ExtResource(1_asset)"
                }
            },
            "parent": 0,
            "type": "Node3D"
        }
    ]
}
)JSON";
        std::ofstream out(project_settings.GlobalizePath(hand_world_path),
                          std::ios::binary | std::ios::trunc);
        out << hand_json;
    }

    auto hand_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(hand_world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(hand_scene.IsValid());
    Node* hand_world = hand_scene->Instantiate();
    ASSERT_NE(hand_world, nullptr);
    Node* hand_robot = hand_world->GetNodeOrNull(NodePath("Robot"));
    ASSERT_NE(hand_robot, nullptr);

    PropertyOverride record;
    ASSERT_TRUE(hand_robot->TryGetPropertyOverrideRecord(NodePath("Left"), "semantic_label", &record));
    EXPECT_EQ(record.status, PropertyOverrideStatus::Unresolved);
    EXPECT_FALSE(record.value.is_valid());
    ASSERT_TRUE(record.raw_json.has_value());
    EXPECT_EQ(record.raw_json->get<std::string>(), "ExtResource(1_asset)");

    auto hand_resaved = MakeRef<PackedScene>();
    ASSERT_TRUE(hand_resaved->Pack(hand_world));
    Object::Delete(hand_world);
    ASSERT_TRUE(ResourceSaver::Save(hand_resaved, hand_resaved_path));

    const Json hand_resaved_json = LoadJsonFile(project_settings.GlobalizePath(hand_resaved_path));
    EXPECT_EQ(hand_resaved_json["__NODES__"][1]["overrides"]["Left"]["semantic_label"].get<std::string>(),
              "ExtResource(1_asset)");
    EXPECT_EQ(hand_resaved_json["__NODES__"][1]["override_types"]["Left"]["semantic_label"].get<std::string>(),
              "String");

    // Restoring Left auto-heals to the exact literal string "ExtResource(1_asset)".
    save_robot("Left", "Visual");
    auto hand_healed_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(hand_resaved_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(hand_healed_scene.IsValid());
    Node* hand_healed = hand_healed_scene->Instantiate();
    ASSERT_NE(hand_healed, nullptr);
    EXPECT_EQ(hand_healed->GetNodeOrNull(NodePath("Robot/Left"))->GetSemanticLabel(), "ExtResource(1_asset)");
    Object::Delete(hand_healed);

    // 2. Gobot-saved v4 file emits explicit override_types ("String" vs "Resource") for disambiguation.
    auto robot_asset = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(asset_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(robot_asset.IsValid());
    auto* world = Object::New<Node3D>();
    world->SetName("World");
    Node* robot_inst = robot_asset->Instantiate();
    ASSERT_NE(robot_inst, nullptr);
    robot_inst->SetName("Robot");
    robot_inst->SetSceneInstance(robot_asset);
    world->AddChild(robot_inst);
    ASSERT_TRUE(robot_inst->SetPropertyOverride(
            NodePath("Left"), "semantic_label", Variant(std::string("ExtResource(1_exact_id)"))));
    ASSERT_TRUE(robot_inst->SetPropertyOverride(
            NodePath("Visual"), "material", Variant(Ref<Material>(ext_mat))));

    auto saved_world = MakeRef<PackedScene>();
    ASSERT_TRUE(saved_world->Pack(world));
    Object::Delete(world);
    ASSERT_TRUE(ResourceSaver::Save(saved_world, saved_world_path));

    // Rewrite the literal string on disk to collide with the actual ext-resource ID of the material!
    Json saved_json = LoadJsonFile(project_settings.GlobalizePath(saved_world_path));
    ASSERT_TRUE(saved_json["__NODES__"][1].contains("override_types"));
    EXPECT_EQ(saved_json["__NODES__"][1]["override_types"]["Left"]["semantic_label"].get<std::string>(), "String");
    EXPECT_EQ(saved_json["__NODES__"][1]["override_types"]["Visual"]["material"].get<std::string>(), "Resource");
    const std::string real_mat_ref = saved_json["__NODES__"][1]["overrides"]["Visual"]["material"].get<std::string>();
    saved_json["__NODES__"][1]["overrides"]["Left"]["semantic_label"] = real_mat_ref;
    {
        std::ofstream out(project_settings.GlobalizePath(saved_world_path),
                          std::ios::binary | std::ios::trunc);
        out << saved_json.dump(4);
    }

    // Rename both targets so both become dangling, reload, and re-save.
    save_robot("Left_v2", "Visual_v2");
    auto dangling_saved = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(saved_world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(dangling_saved.IsValid());
    Node* dangling_root = dangling_saved->Instantiate();
    ASSERT_NE(dangling_root, nullptr);
    Node* dangling_bot = dangling_root->GetNodeOrNull(NodePath("Robot"));
    ASSERT_NE(dangling_bot, nullptr);
    ASSERT_TRUE(dangling_bot->TryGetPropertyOverrideRecord(NodePath("Left"), "semantic_label", &record));
    EXPECT_EQ(record.status, PropertyOverrideStatus::Unresolved);
    EXPECT_FALSE(record.value.is_valid());
    ASSERT_TRUE(record.raw_json.has_value());
    EXPECT_EQ(record.raw_json->get<std::string>(), real_mat_ref);

    ASSERT_TRUE(dangling_bot->TryGetPropertyOverrideRecord(NodePath("Visual"), "material", &record));
    EXPECT_EQ(record.status, PropertyOverrideStatus::Unresolved);
    EXPECT_TRUE(record.value.is_valid());

    auto resaved_world = MakeRef<PackedScene>();
    ASSERT_TRUE(resaved_world->Pack(dangling_root));
    Object::Delete(dangling_root);
    ASSERT_TRUE(ResourceSaver::Save(resaved_world, saved_resaved_path));
    const Json resaved_json = LoadJsonFile(project_settings.GlobalizePath(saved_resaved_path));
    EXPECT_EQ(resaved_json["__NODES__"][1]["overrides"]["Left"]["semantic_label"].get<std::string>(), real_mat_ref);
    EXPECT_EQ(resaved_json["__NODES__"][1]["override_types"]["Left"]["semantic_label"].get<std::string>(), "String");
    EXPECT_EQ(resaved_json["__NODES__"][1]["override_types"]["Visual"]["material"].get<std::string>(), "Resource");

    // 3. Canonical v1 non-instance Motion-mode robot with motion_reference_position does not double-rotate,
    //    while legacy v3 Motion-mode documents are rejected until offline migration.
    {
        const std::string v1_motion = R"JSON({
    "__VERSION__": 1,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        {
            "name": "MotionBot",
            "parent": -1,
            "type": "Robot3D",
            "properties": {
                "mode": "Motion"
            }
        },
        {
            "name": "Hinge",
            "parent": 0,
            "type": "Joint3D",
            "properties": {
                "joint_type": "Revolute",
                "axis": {"matrix_data": {"rows": 3, "cols": 1, "storage": [0.0, 0.0, 1.0]}},
                "lower_limit": -3.0,
                "upper_limit": 3.0,
                "joint_position": 1.0,
                "motion_reference_position": 1.0
            }
        },
        {
            "name": "Arm",
            "parent": 1,
            "type": "Link3D",
            "properties": {
                "position": {"matrix_data": {"rows": 3, "cols": 1, "storage": [1.0, 0.0, 0.0]}}
            }
        }
    ]
}
)JSON";
        std::ofstream out(project_settings.GlobalizePath(v3_motion_path),
                          std::ios::binary | std::ios::trunc);
        out << v1_motion;
    }

    auto v1_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(v3_motion_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(v1_scene.IsValid());
    Node* v1_root = v1_scene->Instantiate();
    ASSERT_NE(v1_root, nullptr);
    auto* v1_joint = Object::PointerCastTo<Joint3D>(v1_root->GetNodeOrNull(NodePath("Hinge")));
    auto* v1_arm = Object::PointerCastTo<Link3D>(v1_root->GetNodeOrNull(NodePath("Hinge/Arm")));
    ASSERT_NE(v1_joint, nullptr);
    ASSERT_NE(v1_arm, nullptr);
    EXPECT_TRUE(v1_joint->IsMotionModeEnabled());
    EXPECT_NEAR(v1_joint->GetJointPosition(), 1.0, 1.0e-5);
    EXPECT_NEAR(v1_joint->GetMotionReferencePosition(), 1.0, 1.0e-5);
    EXPECT_TRUE(v1_arm->GetPosition().isApprox(Vector3(1.0, 0.0, 0.0), 1.0e-5));
    Object::Delete(v1_root);

    // Unmigrated legacy v3 document is rejected by MigrateSceneDocumentToCurrentVersion.
    {
        Json legacy_v3 = Json::parse(R"JSON({
    "__VERSION__": 3,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        {"name": "OuterMotion", "parent": -1, "type": "Robot3D", "properties": {"mode": "Motion"}}
    ]
}
)JSON");
        const SceneDocumentMigrationResult migration =
                MigrateSceneDocumentToCurrentVersion(legacy_v3, "res://p12f_v3_rejected.jscn");
        EXPECT_FALSE(migration.ok);
    }
}

TEST_F(TestResourceFormatScene, p13d_v4_overflow_or_incompatible_override_preserves_rejected_payload_when_source_restores_property) {
    using namespace gobot;

    const std::string rig_path = "res://p13d_overflow_rig.jscn";
    const std::string world_path = "res://p13d_overflow_world.jscn";
    const std::string resaved_world_path = "res://p13d_overflow_world_resaved.jscn";

    // Step 1: Source asset initially has Cam as a plain Node3D (no fov_y / z_far).
    {
        auto* rig = Object::New<Node3D>();
        rig->SetName("Rig");
        auto* cam_placeholder = Object::New<Node3D>();
        cam_placeholder->SetName("Cam");
        cam_placeholder->SetPosition(Vector3(2.0, 3.0, 4.0));
        auto* aux_cam = Object::New<Camera3D>();
        aux_cam->SetName("AuxCam");
        aux_cam->SetFovy(55.0f);
        rig->AddChild(cam_placeholder);
        rig->AddChild(aux_cam);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(rig));
        Object::Delete(rig);
        ASSERT_TRUE(ResourceSaver::Save(packed, rig_path));
    }

    // Write a v4 world with a large float override (fov_y = 1e60: overflows float in f32,
    // rejected by Camera3D range validation in f64), an int32 overflow override
    // (image_width = 4294967296: overflows int32_t in both f32 and f64), a mismatched compound
    // override (Color JSON on Vector3 position), and a null scalar override (z_far = null).
    {
        const std::string world_json_text = R"JSON({
    "__VERSION__": 1,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [
        {
            "__ID__": "1_rig",
            "__PATH__": "res://p13d_overflow_rig.jscn",
            "__TYPE__": "PackedScene"
        }
    ],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        {
            "name": "World",
            "parent": -1,
            "properties": {},
            "type": "Node3D"
        },
        {
            "instance": "ExtResource(1_rig)",
            "name": "RigInst",
            "overrides": {
                "Cam": {
                    "fov_y": 1e60,
                    "image_width": 4294967296,
                    "position": {"red": 1.0, "green": 0.2, "blue": 0.1, "alpha": 1.0},
                    "z_far": null
                }
            },
            "parent": 0,
            "type": "Node3D"
        }
    ]
}
)JSON";
        std::ofstream out(project_settings.GlobalizePath(world_path),
                          std::ios::binary | std::ios::trunc);
        out << world_json_text;
    }

    // Loads cleanly while Cam is a Node3D: fov_y, image_width & z_far are Unresolved; mismatched position is Rejected.
    {
        auto world_scene = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
        ASSERT_TRUE(world_scene.IsValid());
        Node* world = world_scene->Instantiate();
        ASSERT_NE(world, nullptr);
        Node* rig_inst = world->GetNodeOrNull(NodePath("RigInst"));
        ASSERT_NE(rig_inst, nullptr);
        PropertyOverride rec;
        ASSERT_TRUE(rig_inst->TryGetPropertyOverrideRecord(NodePath("Cam"), "fov_y", &rec));
        EXPECT_EQ(rec.status, PropertyOverrideStatus::Unresolved);
        ASSERT_TRUE(rec.raw_json.has_value());
        EXPECT_DOUBLE_EQ(rec.raw_json->get<double>(), 1e60);
        ASSERT_TRUE(rig_inst->TryGetPropertyOverrideRecord(NodePath("Cam"), "image_width", &rec));
        EXPECT_EQ(rec.status, PropertyOverrideStatus::Unresolved);
        ASSERT_TRUE(rec.raw_json.has_value());
        EXPECT_EQ(rec.raw_json->get<std::int64_t>(), 4294967296LL);
        Object::Delete(world);
    }

    // Step 2: Restore Cam in the source asset to a Camera3D with fov_y = 75.0f, z_far = 1000.0f, image_width = 640.
    {
        auto* rig = Object::New<Node3D>();
        rig->SetName("Rig");
        auto* cam = Object::New<Camera3D>();
        cam->SetName("Cam");
        cam->SetPosition(Vector3(2.0, 3.0, 4.0));
        cam->SetFovy(75.0f);
        cam->SetFar(1000.0f);
        cam->SetImageWidth(640);
        auto* aux_cam = Object::New<Camera3D>();
        aux_cam->SetName("AuxCam");
        aux_cam->SetFovy(55.0f);
        aux_cam->SetImageWidth(320);
        rig->AddChild(cam);
        rig->AddChild(aux_cam);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(rig));
        Object::Delete(rig);
        ASSERT_TRUE(ResourceSaver::Save(packed, rig_path));
    }

    // Step 3: Reloading the v4 world must succeed, preserving all four incompatible payloads as Rejected.
    auto reloaded_world_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(reloaded_world_scene.IsValid());
    EXPECT_FLOAT_EQ(
            reloaded_world_scene->GetInheritedProperty(NodePath("RigInst/Cam"), "fov_y").convert<float>(),
            75.0f);
    EXPECT_FLOAT_EQ(
            reloaded_world_scene->GetInheritedProperty(NodePath("RigInst/Cam"), "z_far").convert<float>(),
            1000.0f);
    EXPECT_EQ(
            reloaded_world_scene->GetInheritedProperty(NodePath("RigInst/Cam"), "image_width").convert<int>(),
            640);
    EXPECT_TRUE(
            reloaded_world_scene->GetInheritedProperty(NodePath("RigInst/Cam"), "position")
                    .convert<Vector3>()
                    .isApprox(Vector3(2.0, 3.0, 4.0), 1.0e-5));

    Node* world = reloaded_world_scene->Instantiate();
    ASSERT_NE(world, nullptr);
    Node* rig_inst = world->GetNodeOrNull(NodePath("RigInst"));
    auto* cam = Object::PointerCastTo<Camera3D>(rig_inst->GetNodeOrNull(NodePath("Cam")));
    auto* aux_cam = Object::PointerCastTo<Camera3D>(rig_inst->GetNodeOrNull(NodePath("AuxCam")));
    ASSERT_NE(rig_inst, nullptr);
    ASSERT_NE(cam, nullptr);
    ASSERT_NE(aux_cam, nullptr);

    EXPECT_FLOAT_EQ(cam->GetFovy(), 75.0f);
    EXPECT_FLOAT_EQ(cam->GetFar(), 1000.0f);
    EXPECT_EQ(cam->GetImageWidth(), 640);
    EXPECT_TRUE(cam->GetPosition().isApprox(Vector3(2.0, 3.0, 4.0), 1.0e-5));

    auto expect_fov_y_rejected_1e60 = [](const PropertyOverride& r) {
        EXPECT_EQ(r.status, PropertyOverrideStatus::Rejected);
        if constexpr (std::is_same_v<RealType, float>) {
            // 1e60 overflows IEEE-754 float during strict JSON deserialization.
            EXPECT_FALSE(r.value.is_valid());
            ASSERT_TRUE(r.raw_json.has_value());
            EXPECT_DOUBLE_EQ(r.raw_json->get<double>(), 1e60);
        } else {
            // 1e60 fits in double and is rejected by Camera3D::ValidatePropertyValue().
            ASSERT_TRUE(r.value.is_valid());
            EXPECT_DOUBLE_EQ(r.value.get_value<double>(), 1e60);
            EXPECT_FALSE(r.raw_json.has_value());
        }
    };
    auto expect_image_width_overflow_rejected = [](const PropertyOverride& r) {
        // 4294967296 overflows int32_t during strict JSON deserialization in both f32 and f64 builds.
        EXPECT_EQ(r.status, PropertyOverrideStatus::Rejected);
        EXPECT_FALSE(r.value.is_valid());
        ASSERT_TRUE(r.raw_json.has_value());
        EXPECT_EQ(r.raw_json->get<std::int64_t>(), 4294967296LL);
    };

    PropertyOverride rec;
    ASSERT_TRUE(rig_inst->TryGetPropertyOverrideRecord(NodePath("Cam"), "fov_y", &rec));
    expect_fov_y_rejected_1e60(rec);

    ASSERT_TRUE(rig_inst->TryGetPropertyOverrideRecord(NodePath("Cam"), "image_width", &rec));
    expect_image_width_overflow_rejected(rec);

    ASSERT_TRUE(rig_inst->TryGetPropertyOverrideRecord(NodePath("Cam"), "position", &rec));
    EXPECT_EQ(rec.status, PropertyOverrideStatus::Rejected);
    EXPECT_FALSE(rec.value.is_valid());
    ASSERT_TRUE(rec.raw_json.has_value());
    ASSERT_TRUE(rec.raw_json->is_object());
    EXPECT_TRUE(rec.raw_json->contains("red"));

    ASSERT_TRUE(rig_inst->TryGetPropertyOverrideRecord(NodePath("Cam"), "z_far", &rec));
    EXPECT_EQ(rec.status, PropertyOverrideStatus::Rejected);
    EXPECT_FALSE(rec.value.is_valid());
    ASSERT_TRUE(rec.raw_json.has_value());
    EXPECT_TRUE(rec.raw_json->is_null());

    // Re-packing and saving preserves rejected payloads verbatim on disk.
    auto repacked = MakeRef<PackedScene>();
    ASSERT_TRUE(repacked->Pack(world));
    ASSERT_TRUE(ResourceSaver::Save(repacked, resaved_world_path));
    const Json resaved = LoadJsonFile(project_settings.GlobalizePath(resaved_world_path));
    ASSERT_TRUE(resaved["__NODES__"][1].contains("overrides"));
    EXPECT_DOUBLE_EQ(resaved["__NODES__"][1]["overrides"]["Cam"]["fov_y"].get<double>(), 1e60);
    EXPECT_EQ(resaved["__NODES__"][1]["overrides"]["Cam"]["image_width"].get<std::int64_t>(), 4294967296LL);
    EXPECT_TRUE(resaved["__NODES__"][1]["overrides"]["Cam"]["position"].contains("red"));
    EXPECT_TRUE(resaved["__NODES__"][1]["overrides"]["Cam"]["z_far"].is_null());

    // Clear + Undo, Overwrite + Undo, and failed Rebind must all preserve Rejected status and payload.
    SceneCommandStack stack;
    EXPECT_FALSE(stack.Execute(std::make_unique<RebindPropertyOverrideCommand>(
            rig_inst->GetInstanceId(), NodePath("Cam"), "fov_y", NodePath("AuxCam"), "fov_y")));
    EXPECT_FLOAT_EQ(aux_cam->GetFovy(), 55.0f);
    ASSERT_TRUE(rig_inst->TryGetPropertyOverrideRecord(NodePath("Cam"), "fov_y", &rec));
    expect_fov_y_rejected_1e60(rec);

    EXPECT_FALSE(stack.Execute(std::make_unique<RebindPropertyOverrideCommand>(
            rig_inst->GetInstanceId(), NodePath("Cam"), "image_width", NodePath("AuxCam"), "image_width")));
    EXPECT_EQ(aux_cam->GetImageWidth(), 320);
    ASSERT_TRUE(rig_inst->TryGetPropertyOverrideRecord(NodePath("Cam"), "image_width", &rec));
    expect_image_width_overflow_rejected(rec);

    ASSERT_TRUE(stack.Execute(std::make_unique<ClearPropertyOverrideCommand>(
            rig_inst->GetInstanceId(), NodePath("Cam"), "fov_y")));
    EXPECT_FALSE(rig_inst->HasPropertyOverride(NodePath("Cam"), "fov_y"));
    ASSERT_TRUE(stack.Undo());
    ASSERT_TRUE(rig_inst->TryGetPropertyOverrideRecord(NodePath("Cam"), "fov_y", &rec));
    expect_fov_y_rejected_1e60(rec);

    ASSERT_TRUE(stack.Execute(std::make_unique<ClearPropertyOverrideCommand>(
            rig_inst->GetInstanceId(), NodePath("Cam"), "image_width")));
    EXPECT_FALSE(rig_inst->HasPropertyOverride(NodePath("Cam"), "image_width"));
    ASSERT_TRUE(stack.Undo());
    ASSERT_TRUE(rig_inst->TryGetPropertyOverrideRecord(NodePath("Cam"), "image_width", &rec));
    expect_image_width_overflow_rejected(rec);

    ASSERT_TRUE(stack.Execute(std::make_unique<SetObjectPropertyCommand>(
            cam->GetInstanceId(), "fov_y", Variant(static_cast<RealType>(60.0)), false)));
    EXPECT_FLOAT_EQ(cam->GetFovy(), 60.0f);
    ASSERT_TRUE(rig_inst->TryGetPropertyOverrideRecord(NodePath("Cam"), "fov_y", &rec));
    EXPECT_EQ(rec.status, PropertyOverrideStatus::Applied);
    ASSERT_TRUE(stack.Undo());
    EXPECT_FLOAT_EQ(cam->GetFovy(), 75.0f);
    ASSERT_TRUE(rig_inst->TryGetPropertyOverrideRecord(NodePath("Cam"), "fov_y", &rec));
    expect_fov_y_rejected_1e60(rec);

    ASSERT_TRUE(stack.Execute(std::make_unique<SetObjectPropertyCommand>(
            cam->GetInstanceId(), "image_width", Variant(800), false)));
    EXPECT_EQ(cam->GetImageWidth(), 800);
    ASSERT_TRUE(rig_inst->TryGetPropertyOverrideRecord(NodePath("Cam"), "image_width", &rec));
    EXPECT_EQ(rec.status, PropertyOverrideStatus::Applied);
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(cam->GetImageWidth(), 640);
    ASSERT_TRUE(rig_inst->TryGetPropertyOverrideRecord(NodePath("Cam"), "image_width", &rec));
    expect_image_width_overflow_rejected(rec);

    Object::Delete(world);
}

TEST_F(TestResourceFormatScene, p13d_restored_nested_raw_json_override_matches_inherited_query_and_revert) {
    using namespace gobot;

    // 1. Leaf asset starts with Cam as a plain Node3D (missing fov_y).
    auto leaf = MakeRef<PackedScene>();
    {
        auto* leaf_root = Object::New<Node3D>();
        leaf_root->SetName("Leaf");
        auto* cam_placeholder = Object::New<Node3D>();
        cam_placeholder->SetName("Cam");
        leaf_root->AddChild(cam_placeholder);
        ASSERT_TRUE(leaf->Pack(leaf_root));
        Object::Delete(leaf_root);
    }

    // 2. Mid asset instantiates leaf and carries an unresolved raw_json override fov_y = 65.
    auto mid = MakeRef<PackedScene>();
    {
        SceneState::NodeData mid_root;
        mid_root.type = "Node3D";
        mid_root.name = "Mid";
        mid_root.parent = -1;
        mid_root.instance = leaf;
        mid_root.overrides.push_back({
                NodePath("Cam"),
                "fov_y",
                Variant(),
                Json(65.0),
                PropertyOverrideStatus::Unresolved});
        mid->GetState()->AddNode(mid_root);
    }

    // 3. Outer world instantiates mid with an outer override fov_y = 50.
    auto world_scene = MakeRef<PackedScene>();
    {
        SceneState::NodeData world_root;
        world_root.type = "Node3D";
        world_root.name = "World";
        world_root.parent = -1;
        world_scene->GetState()->AddNode(world_root);

        SceneState::NodeData mid_inst;
        mid_inst.type = "Node3D";
        mid_inst.name = "MidInst";
        mid_inst.parent = 0;
        mid_inst.instance = mid;
        mid_inst.overrides.push_back({
                NodePath("Cam"),
                "fov_y",
                Variant(50.0f),
                std::nullopt,
                PropertyOverrideStatus::Applied});
        world_scene->GetState()->AddNode(mid_inst);
    }

    // Prime caches while Cam is still a plain Node3D.
    EXPECT_FALSE(mid->TryGetInheritedProperty(NodePath("Cam"), "fov_y", nullptr));

    // 4. Restore Cam in memory on leaf to Camera3D with default fov_y = 75.
    {
        auto* restored_leaf = Object::New<Node3D>();
        restored_leaf->SetName("Leaf");
        auto* restored_cam = Object::New<Camera3D>();
        restored_cam->SetName("Cam");
        restored_cam->SetFovy(75.0f);
        restored_leaf->AddChild(restored_cam);
        ASSERT_TRUE(leaf->Pack(restored_leaf));
        Object::Delete(restored_leaf);
    }

    // 5. Direct instantiation of mid AND inherited query on mid MUST agree on fov_y = 65.
    {
        Node* mid_node = mid->Instantiate();
        ASSERT_NE(mid_node, nullptr);
        auto* mid_cam = Object::PointerCastTo<Camera3D>(mid_node->GetNodeOrNull(NodePath("Cam")));
        ASSERT_NE(mid_cam, nullptr);
        EXPECT_FLOAT_EQ(mid_cam->GetFovy(), 65.0f);
        Object::Delete(mid_node);
    }

    Variant mid_inherited;
    ASSERT_TRUE(mid->TryGetInheritedProperty(NodePath("Cam"), "fov_y", &mid_inherited));
    EXPECT_FLOAT_EQ(mid_inherited.convert<float>(), 65.0f);

    // 6. Outer world instantiation, inherited query, and Revert to Source MUST also yield 65 (not 75).
    Node* world = world_scene->Instantiate();
    ASSERT_NE(world, nullptr);
    Node* mid_inst_node = world->GetNodeOrNull(NodePath("MidInst"));
    auto* world_cam = Object::PointerCastTo<Camera3D>(world->GetNodeOrNull(NodePath("MidInst/Cam")));
    ASSERT_NE(mid_inst_node, nullptr);
    ASSERT_NE(world_cam, nullptr);
    EXPECT_FLOAT_EQ(world_cam->GetFovy(), 50.0f);

    Variant outer_inherited;
    ASSERT_TRUE(mid_inst_node->TryGetInheritedProperty(NodePath("Cam"), "fov_y", &outer_inherited));
    EXPECT_FLOAT_EQ(outer_inherited.convert<float>(), 65.0f);

    ASSERT_TRUE(mid_inst_node->ClearPropertyOverride(NodePath("Cam"), "fov_y"));
    EXPECT_FLOAT_EQ(world_cam->GetFovy(), 65.0f);

    Object::Delete(world);
}

TEST_F(TestResourceFormatScene, p13d_invalid_matrix_override_payload_preserved_as_rejected) {
    using namespace gobot;

    const std::string rig_path = "res://p13d_bad_matrix_rig.jscn";
    const std::string world_path = "res://p13d_bad_matrix_world.jscn";
    const std::string resaved_path = "res://p13d_bad_matrix_world_resaved.jscn";

    {
        auto* rig = Object::New<Node3D>();
        rig->SetName("Rig");
        auto* cam = Object::New<Node3D>();
        cam->SetName("Cam");
        cam->SetPosition(Vector3(2.0, 3.0, 4.0));
        auto* aux = Object::New<Node3D>();
        aux->SetName("Aux");
        aux->SetPosition(Vector3(5.0, 6.0, 7.0));
        aux->SetScale(Vector3(1.5, 2.5, 3.5));
        rig->AddChild(cam);
        rig->AddChild(aux);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(rig));
        Object::Delete(rig);
        ASSERT_TRUE(ResourceSaver::Save(packed, rig_path));
    }

    {
        const std::string world_json_text = R"JSON({
    "__VERSION__": 1,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [
        {
            "__ID__": "1_rig",
            "__PATH__": "res://p13d_bad_matrix_rig.jscn",
            "__TYPE__": "PackedScene"
        }
    ],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        {
            "name": "World",
            "parent": -1,
            "properties": {},
            "type": "Node3D"
        },
        {
            "instance": "ExtResource(1_rig)",
            "name": "RigInst",
            "overrides": {
                "Cam": {
                    "position": {
                        "matrix_data": {
                            "rows": 3,
                            "cols": 1,
                            "storage": [1.0, 2.0]
                        }
                    }
                },
                "Aux": {
                    "position": {
                        "matrix_data": {
                            "rows": 2,
                            "cols": 1,
                            "storage": [1.0, 2.0]
                        }
                    },
                    "scale": {}
                }
            },
            "parent": 0,
            "type": "Node3D"
        }
    ]
}
)JSON";
        std::ofstream out(project_settings.GlobalizePath(world_path),
                          std::ios::binary | std::ios::trunc);
        out << world_json_text;
    }

    auto world_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(world_scene.IsValid());

    // Inherited queries must retain the untouched source positions and scale.
    EXPECT_TRUE(world_scene->GetInheritedProperty(NodePath("RigInst/Cam"), "position")
                        .convert<Vector3>()
                        .isApprox(Vector3(2.0, 3.0, 4.0), 1.0e-5));
    EXPECT_TRUE(world_scene->GetInheritedProperty(NodePath("RigInst/Aux"), "position")
                        .convert<Vector3>()
                        .isApprox(Vector3(5.0, 6.0, 7.0), 1.0e-5));
    EXPECT_TRUE(world_scene->GetInheritedProperty(NodePath("RigInst/Aux"), "scale")
                        .convert<Vector3>()
                        .isApprox(Vector3(1.5, 2.5, 3.5), 1.0e-5));

    Node* world = world_scene->Instantiate();
    ASSERT_NE(world, nullptr);
    Node* rig_inst = world->GetNodeOrNull(NodePath("RigInst"));
    auto* cam = Object::PointerCastTo<Node3D>(rig_inst->GetNodeOrNull(NodePath("Cam")));
    auto* aux = Object::PointerCastTo<Node3D>(rig_inst->GetNodeOrNull(NodePath("Aux")));
    ASSERT_NE(rig_inst, nullptr);
    ASSERT_NE(cam, nullptr);
    ASSERT_NE(aux, nullptr);

    EXPECT_TRUE(cam->GetPosition().isApprox(Vector3(2.0, 3.0, 4.0), 1.0e-5));
    EXPECT_TRUE(aux->GetPosition().isApprox(Vector3(5.0, 6.0, 7.0), 1.0e-5));
    EXPECT_TRUE(aux->GetScale().isApprox(Vector3(1.5, 2.5, 3.5), 1.0e-5));

    PropertyOverride rec;
    ASSERT_TRUE(rig_inst->TryGetPropertyOverrideRecord(NodePath("Cam"), "position", &rec));
    EXPECT_EQ(rec.status, PropertyOverrideStatus::Rejected);
    EXPECT_FALSE(rec.value.is_valid());
    ASSERT_TRUE(rec.raw_json.has_value());
    EXPECT_EQ((*rec.raw_json)["matrix_data"]["rows"].get<int>(), 3);
    EXPECT_EQ((*rec.raw_json)["matrix_data"]["storage"].size(), 2u);

    ASSERT_TRUE(rig_inst->TryGetPropertyOverrideRecord(NodePath("Aux"), "position", &rec));
    EXPECT_EQ(rec.status, PropertyOverrideStatus::Rejected);
    EXPECT_FALSE(rec.value.is_valid());
    ASSERT_TRUE(rec.raw_json.has_value());
    EXPECT_EQ((*rec.raw_json)["matrix_data"]["rows"].get<int>(), 2);

    ASSERT_TRUE(rig_inst->TryGetPropertyOverrideRecord(NodePath("Aux"), "scale", &rec));
    EXPECT_EQ(rec.status, PropertyOverrideStatus::Rejected);
    EXPECT_FALSE(rec.value.is_valid());
    ASSERT_TRUE(rec.raw_json.has_value());
    EXPECT_TRUE(rec.raw_json->is_object() && rec.raw_json->empty());

    // Re-pack and resave must preserve all three rejected JSON payloads verbatim.
    auto repacked = MakeRef<PackedScene>();
    ASSERT_TRUE(repacked->Pack(world));
    ASSERT_TRUE(ResourceSaver::Save(repacked, resaved_path));
    const Json resaved = LoadJsonFile(project_settings.GlobalizePath(resaved_path));
    EXPECT_EQ(resaved["__NODES__"][1]["overrides"]["Cam"]["position"]["matrix_data"]["storage"].size(), 2u);
    EXPECT_EQ(resaved["__NODES__"][1]["overrides"]["Aux"]["position"]["matrix_data"]["rows"].get<int>(), 2);
    EXPECT_TRUE(resaved["__NODES__"][1]["overrides"]["Aux"]["scale"].empty());

    Object::Delete(world);
}

TEST_F(TestResourceFormatScene, p13d_partial_compound_override_rejected_consistently_and_clamped_inherited_light_range) {
    using namespace gobot;

    const std::string light_base_path = "res://p13d_light_base.jscn";
    const std::string world_direct_path = "res://p13d_world_partial_color_direct.jscn";
    const std::string world_raw_path = "res://p13d_world_partial_color_raw.jscn";
    const std::string mid_clamped_path = "res://p13d_mid_clamped_range.jscn";
    const std::string spot_base_path = "res://p13d_spot_base.jscn";
    const std::string spot_mid_path = "res://p13d_spot_mid.jscn";
    const std::string plain_clamped_path = "res://p13d_plain_clamped_light.jscn";

    // 1. Base PointLight3D asset with distinct non-default color and range.
    {
        auto* root = Object::New<PointLight3D>();
        root->SetName("Lamp");
        root->SetColor(Color(0.2f, 0.4f, 0.6f, 0.8f));
        root->SetRange(10.0);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(root));
        ASSERT_TRUE(ResourceSaver::Save(packed, light_base_path));
        Object::Delete(root);
    }

    // 2. Direct v4 load of partial Color override {"red": 0.25} must reject instead of default-filling G/B/A.
    {
        const char* json_text = R"JSON(
{
    "__VERSION__": 1,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [
        { "__ID__": "1_lamp", "__PATH__": "res://p13d_light_base.jscn", "__TYPE__": "PackedScene" }
    ],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        { "name": "World", "parent": -1, "properties": {}, "type": "Node3D" },
        {
            "instance": "ExtResource(1_lamp)",
            "name": "LampInst",
            "overrides": {
                ".": {
                    "color": { "red": 0.25 }
                }
            },
            "parent": 0,
            "type": "PointLight3D"
        }
    ]
}
)JSON";
        std::ofstream out(project_settings.GlobalizePath(world_direct_path),
                          std::ios::binary | std::ios::trunc);
        out << json_text;
    }

    auto world_direct = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_direct_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(world_direct.IsValid());
    Node* direct_root = world_direct->Instantiate();
    ASSERT_NE(direct_root, nullptr);
    auto* direct_lamp = Object::PointerCastTo<PointLight3D>(direct_root->GetNodeOrNull(NodePath("LampInst")));
    ASSERT_NE(direct_lamp, nullptr);
    EXPECT_NEAR(direct_lamp->GetColor().red(), 0.2f, 1.0e-5f);
    EXPECT_NEAR(direct_lamp->GetColor().green(), 0.4f, 1.0e-5f);
    EXPECT_NEAR(direct_lamp->GetColor().blue(), 0.6f, 1.0e-5f);
    EXPECT_NEAR(direct_lamp->GetColor().alpha(), 0.8f, 1.0e-5f);

    PropertyOverride direct_rec;
    ASSERT_TRUE(direct_lamp->TryGetPropertyOverrideRecord(NodePath("."), "color", &direct_rec));
    EXPECT_EQ(direct_rec.status, PropertyOverrideStatus::Rejected);
    EXPECT_FALSE(direct_rec.value.is_valid());
    ASSERT_TRUE(direct_rec.raw_json.has_value());
    EXPECT_EQ(direct_rec.raw_json->size(), 1u);
    EXPECT_NEAR((*direct_rec.raw_json)["red"].get<double>(), 0.25, 1.0e-6);
    Object::Delete(direct_root);

    // 3. Raw JSON restore of the exact same partial Color payload must reject identically.
    {
        const char* json_text = R"JSON(
{
    "__VERSION__": 1,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [
        { "__ID__": "1_lamp", "__PATH__": "res://p13d_light_base.jscn", "__TYPE__": "PackedScene" }
    ],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        { "name": "World", "parent": -1, "properties": {}, "type": "Node3D" },
        {
            "instance": "ExtResource(1_lamp)",
            "name": "LampInst",
            "overrides": {
                "MissingLamp": {
                    "color": { "red": 0.25 }
                }
            },
            "parent": 0,
            "type": "PointLight3D"
        }
    ]
}
)JSON";
        std::ofstream out(project_settings.GlobalizePath(world_raw_path),
                          std::ios::binary | std::ios::trunc);
        out << json_text;
    }

    auto world_raw = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_raw_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(world_raw.IsValid());
    Node* raw_root = world_raw->Instantiate();
    ASSERT_NE(raw_root, nullptr);
    auto* raw_lamp = Object::PointerCastTo<PointLight3D>(raw_root->GetNodeOrNull(NodePath("LampInst")));
    ASSERT_NE(raw_lamp, nullptr);
    RebindPropertyOverrideCommand rebind_partial(
            raw_lamp->GetInstanceId(), NodePath("MissingLamp"), "color", NodePath("."), "color");
    EXPECT_FALSE(rebind_partial.Do());
    EXPECT_NEAR(raw_lamp->GetColor().red(), 0.2f, 1.0e-5f);
    EXPECT_NEAR(raw_lamp->GetColor().green(), 0.4f, 1.0e-5f);
    PropertyOverride raw_rec;
    ASSERT_TRUE(raw_lamp->TryGetPropertyOverrideRecord(NodePath("MissingLamp"), "color", &raw_rec));
    EXPECT_EQ(raw_rec.status, PropertyOverrideStatus::Unresolved);
    Object::Delete(raw_root);

    // 4. Clamped PointLight3D.range (-3.0 -> 0.001) must match between live node and inherited query.
    {
        const char* json_text = R"JSON(
{
    "__VERSION__": 1,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [
        { "__ID__": "1_lamp", "__PATH__": "res://p13d_light_base.jscn", "__TYPE__": "PackedScene" }
    ],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        {
            "instance": "ExtResource(1_lamp)",
            "name": "LampVariant",
            "overrides": {
                ".": {
                    "range": -3.0
                }
            },
            "parent": -1,
            "type": "PointLight3D"
        }
    ]
}
)JSON";
        std::ofstream out(project_settings.GlobalizePath(mid_clamped_path),
                          std::ios::binary | std::ios::trunc);
        out << json_text;
    }

    auto mid_clamped = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(mid_clamped_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(mid_clamped.IsValid());
    Node* mid_inst = mid_clamped->Instantiate();
    ASSERT_NE(mid_inst, nullptr);
    auto* mid_lamp = Object::PointerCastTo<PointLight3D>(mid_inst);
    ASSERT_NE(mid_lamp, nullptr);
    EXPECT_NEAR(mid_lamp->GetRange(), 0.001, 1.0e-6);
    EXPECT_NEAR(mid_clamped->GetInheritedProperty(NodePath("."), "range").convert<double>(), 0.001, 1.0e-6);
    Variant authored_range;
    ASSERT_TRUE(mid_clamped->TryGetAuthoredInheritedProperty(NodePath("."), "range", &authored_range));
    EXPECT_NEAR(authored_range.convert<double>(), -3.0, 1.0e-6);
    Object::Delete(mid_inst);

    // Outer instance inheriting mid_clamped must also see effective range 0.001 via Node::GetInheritedProperty,
    // AND wrapping mid_clamped in an additional nested PackedScene layer must preserve raw authored -3.0 separately.
    Node* outer_lamp = mid_clamped->Instantiate();
    ASSERT_NE(outer_lamp, nullptr);
    outer_lamp->SetSceneInstance(mid_clamped);
    EXPECT_NEAR(Object::PointerCastTo<PointLight3D>(outer_lamp)->GetRange(), 0.001, 1.0e-6);
    EXPECT_NEAR(outer_lamp->GetInheritedProperty(NodePath("."), "range").convert<double>(), 0.001, 1.0e-6);

    auto* nested_world_root = Object::New<Node3D>();
    nested_world_root->SetName("NestedWorld");
    nested_world_root->AddChild(outer_lamp);
    auto nested_wrapper = MakeRef<PackedScene>();
    ASSERT_TRUE(nested_wrapper->Pack(nested_world_root));
    Object::Delete(nested_world_root);

    Variant nested_authored_range;
    ASSERT_TRUE(nested_wrapper->TryGetAuthoredInheritedProperty(
            NodePath("LampVariant"), "range", &nested_authored_range));
    EXPECT_NEAR(nested_authored_range.convert<double>(), -3.0, 1.0e-6);
    EXPECT_NEAR(nested_wrapper->GetInheritedProperty(NodePath("LampVariant"), "range").convert<double>(),
                0.001,
                1.0e-6);
    Node* nested_inst = nested_wrapper->Instantiate();
    ASSERT_NE(nested_inst, nullptr);
    auto* nested_lamp = Object::PointerCastTo<PointLight3D>(nested_inst->GetNodeOrNull(NodePath("LampVariant")));
    ASSERT_NE(nested_lamp, nullptr);
    EXPECT_NEAR(nested_lamp->GetRange(), 0.001, 1.0e-6);
    Object::Delete(nested_inst);

    // 5. SpotLight3D combining clamped non-coupled range (-3 -> 0.001) and coupled inner_angle (clamped by outer_angle):
    //    evaluating coupled inner_angle must NOT wipe out effective range = 0.001.
    {
        auto* spot = Object::New<SpotLight3D>();
        spot->SetName("Spot");
        spot->SetOuterAngle(40.0);
        spot->SetInnerAngle(25.0);
        spot->SetRange(10.0);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(spot));
        ASSERT_TRUE(ResourceSaver::Save(packed, spot_base_path));
        Object::Delete(spot);

        const char* json_text = R"JSON(
{
    "__VERSION__": 1,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [
        { "__ID__": "1_spot", "__PATH__": "res://p13d_spot_base.jscn", "__TYPE__": "PackedScene" }
    ],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        {
            "instance": "ExtResource(1_spot)",
            "name": "SpotVariant",
            "overrides": {
                ".": {
                    "range": -3.0,
                    "outer_angle": 10.0
                }
            },
            "parent": -1,
            "type": "SpotLight3D"
        }
    ]
}
)JSON";
        std::ofstream out(project_settings.GlobalizePath(spot_mid_path),
                          std::ios::binary | std::ios::trunc);
        out << json_text;
    }

    auto spot_mid = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(spot_mid_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(spot_mid.IsValid());
    EXPECT_NEAR(spot_mid->GetInheritedProperty(NodePath("."), "inner_angle").convert<double>(), 10.0, 1.0e-6);
    EXPECT_NEAR(spot_mid->GetInheritedProperty(NodePath("."), "range").convert<double>(), 0.001, 1.0e-6);

    // Wrapping spot_mid in an outer instance that relaxes outer_angle preserves authored range (-3.0) and
    // authored inner_angle (25.0) while matching Instantiate() effective values (range=0.001, inner_angle=10.0).
    {
        Node* spot_inst = spot_mid->Instantiate();
        ASSERT_NE(spot_inst, nullptr);
        spot_inst->SetSceneInstance(spot_mid);
        ASSERT_TRUE(spot_inst->SetPropertyOverride(NodePath("."), "outer_angle", 35.0));
        auto spot_outer = MakeRef<PackedScene>();
        ASSERT_TRUE(spot_outer->Pack(spot_inst));
        Object::Delete(spot_inst);

        Variant outer_authored_range;
        ASSERT_TRUE(spot_outer->TryGetAuthoredInheritedProperty(NodePath("."), "range", &outer_authored_range));
        EXPECT_NEAR(outer_authored_range.convert<double>(), -3.0, 1.0e-6);
        EXPECT_NEAR(spot_outer->GetInheritedProperty(NodePath("."), "range").convert<double>(), 0.001, 1.0e-6);

        Variant outer_authored_inner;
        ASSERT_TRUE(spot_outer->TryGetAuthoredInheritedProperty(NodePath("."), "inner_angle", &outer_authored_inner));
        EXPECT_NEAR(outer_authored_inner.convert<double>(), 25.0, 1.0e-6);
        EXPECT_NEAR(spot_outer->GetInheritedProperty(NodePath("."), "inner_angle").convert<double>(), 10.0, 1.0e-6);

        Node* spot_outer_inst = spot_outer->Instantiate();
        ASSERT_NE(spot_outer_inst, nullptr);
        auto* spot_node = Object::PointerCastTo<SpotLight3D>(spot_outer_inst);
        ASSERT_NE(spot_node, nullptr);
        EXPECT_NEAR(spot_node->GetRange(), 0.001, 1.0e-6);
        EXPECT_NEAR(spot_node->GetInnerAngle(), 10.0, 1.0e-6);
        EXPECT_NEAR(spot_node->GetOuterAngle(), 35.0, 1.0e-6);
        Object::Delete(spot_outer_inst);
    }

    // 6. Plain non-instance PointLight3D with out-of-range authored range in JSON also reports clamped 0.001.
    {
        const char* json_text = R"JSON(
{
    "__VERSION__": 1,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        {
            "name": "PlainLamp",
            "parent": -1,
            "properties": { "range": -3.0 },
            "type": "PointLight3D"
        }
    ]
}
)JSON";
        std::ofstream out(project_settings.GlobalizePath(plain_clamped_path),
                          std::ios::binary | std::ios::trunc);
        out << json_text;
    }
    auto plain_clamped = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(plain_clamped_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(plain_clamped.IsValid());
    EXPECT_NEAR(plain_clamped->GetInheritedProperty(NodePath("."), "range").convert<double>(), 0.001, 1.0e-6);
}

TEST_F(TestResourceFormatScene, p13d_inherited_cache_replays_dependent_joint_position_after_limit_overrides) {
    using namespace gobot;

    const std::string base_path = "res://p13d_cont_joint_base.jscn";
    const std::string mid_wide_path = "res://p13d_cont_joint_mid_wide.jscn";
    const std::string mid_tight_path = "res://p13d_cont_joint_mid_tight.jscn";
    const std::string mid_default_path = "res://p13d_cont_joint_mid_default.jscn";

    // Base asset: Continuous joint at position 5.0 / initial 4.0 with default [-1, 1] limits.
    {
        auto* joint = Object::New<Joint3D>();
        joint->SetName("Joint");
        joint->SetJointType(JointType::Continuous);
        joint->SetLowerLimit(-1.0);
        joint->SetUpperLimit(1.0);
        joint->SetJointPosition(5.0);
        joint->SetInitialPosition(4.0);
        ASSERT_NEAR(joint->GetJointPosition(), 5.0, 1.0e-6);
        ASSERT_NEAR(joint->GetInitialPosition(), 4.0, 1.0e-6);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(joint));
        ASSERT_TRUE(ResourceSaver::Save(packed, base_path));
        Object::Delete(joint);
    }

    auto base_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(base_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(base_scene.IsValid());

    // 1. Mid variant changes Continuous -> Revolute and widens limits to [0, 10] without overriding positions.
    //    Instantiate() preserves joint_position=5.0 and initial_position=4.0; InheritedPropertyCache and outer Revert
    //    must agree (5.0 / 4.0, never the transiently clamped 1.0).
    {
        Node* mid_node = base_scene->Instantiate();
        ASSERT_NE(mid_node, nullptr);
        mid_node->SetSceneInstance(base_scene);
        ASSERT_TRUE(mid_node->SetPropertyOverride(NodePath("."), "joint_type", JointType::Revolute));
        ASSERT_TRUE(mid_node->SetPropertyOverride(NodePath("."), "lower_limit", 0.0));
        ASSERT_TRUE(mid_node->SetPropertyOverride(NodePath("."), "upper_limit", 10.0));
        auto* mid_joint = Object::PointerCastTo<Joint3D>(mid_node);
        ASSERT_NE(mid_joint, nullptr);
        EXPECT_NEAR(mid_joint->GetJointPosition(), 5.0, 1.0e-6);
        EXPECT_NEAR(mid_joint->GetInitialPosition(), 4.0, 1.0e-6);

        auto packed_mid = MakeRef<PackedScene>();
        ASSERT_TRUE(packed_mid->Pack(mid_node));
        ASSERT_TRUE(ResourceSaver::Save(packed_mid, mid_wide_path));
        Object::Delete(mid_node);
    }

    auto mid_wide = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(mid_wide_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(mid_wide.IsValid());
    EXPECT_NEAR(mid_wide->GetInheritedProperty(NodePath("."), "joint_position").convert<double>(), 5.0, 1.0e-6);
    EXPECT_NEAR(mid_wide->GetInheritedProperty(NodePath("."), "initial_position").convert<double>(), 4.0, 1.0e-6);

    Node* mid_wide_inst = mid_wide->Instantiate();
    ASSERT_NE(mid_wide_inst, nullptr);
    auto* mid_wide_joint = Object::PointerCastTo<Joint3D>(mid_wide_inst);
    ASSERT_NE(mid_wide_joint, nullptr);
    EXPECT_NEAR(mid_wide_joint->GetJointPosition(), 5.0, 1.0e-6);
    EXPECT_NEAR(mid_wide_joint->GetInitialPosition(), 4.0, 1.0e-6);

    // Outer instance overrides joint_position to 6.0 and initial_position to 7.0, then Reverts to Source.
    mid_wide_inst->SetSceneInstance(mid_wide);
    ASSERT_TRUE(mid_wide_inst->SetPropertyOverride(NodePath("."), "joint_position", 6.0));
    ASSERT_TRUE(mid_wide_inst->SetPropertyOverride(NodePath("."), "initial_position", 7.0));
    EXPECT_NEAR(mid_wide_joint->GetJointPosition(), 6.0, 1.0e-6);
    EXPECT_NEAR(mid_wide_joint->GetInitialPosition(), 7.0, 1.0e-6);
    ASSERT_TRUE(mid_wide_inst->ClearPropertyOverride(NodePath("."), "joint_position"));
    ASSERT_TRUE(mid_wide_inst->ClearPropertyOverride(NodePath("."), "initial_position"));
    EXPECT_NEAR(mid_wide_joint->GetJointPosition(), 5.0, 1.0e-6);
    EXPECT_NEAR(mid_wide_joint->GetInitialPosition(), 4.0, 1.0e-6);

    // Wrapping mid_wide in another outer PackedScene that overrides only upper_limit=8.0 also retains 5.0.
    ASSERT_TRUE(mid_wide_inst->SetPropertyOverride(NodePath("."), "upper_limit", 8.0));
    auto outer_packed = MakeRef<PackedScene>();
    ASSERT_TRUE(outer_packed->Pack(mid_wide_inst));
    Object::Delete(mid_wide_inst);
    EXPECT_NEAR(outer_packed->GetInheritedProperty(NodePath("."), "joint_position").convert<double>(), 5.0, 1.0e-6);
    Node* outer_reinst = outer_packed->Instantiate();
    ASSERT_NE(outer_reinst, nullptr);
    EXPECT_NEAR(Object::PointerCastTo<Joint3D>(outer_reinst)->GetJointPosition(), 5.0, 1.0e-6);
    Object::Delete(outer_reinst);

    // 2. Mid variant tightening limits to [0, 3]: Instantiate(), cache, and Revert all agree on 3.0.
    {
        Node* tight_node = base_scene->Instantiate();
        ASSERT_NE(tight_node, nullptr);
        tight_node->SetSceneInstance(base_scene);
        ASSERT_TRUE(tight_node->SetPropertyOverride(NodePath("."), "joint_type", JointType::Revolute));
        ASSERT_TRUE(tight_node->SetPropertyOverride(NodePath("."), "lower_limit", 0.0));
        ASSERT_TRUE(tight_node->SetPropertyOverride(NodePath("."), "upper_limit", 3.0));
        auto packed_tight = MakeRef<PackedScene>();
        ASSERT_TRUE(packed_tight->Pack(tight_node));
        ASSERT_TRUE(ResourceSaver::Save(packed_tight, mid_tight_path));
        Object::Delete(tight_node);
    }
    auto mid_tight = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(mid_tight_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(mid_tight.IsValid());
    EXPECT_NEAR(mid_tight->GetInheritedProperty(NodePath("."), "joint_position").convert<double>(), 3.0, 1.0e-6);
    Node* tight_inst = mid_tight->Instantiate();
    ASSERT_NE(tight_inst, nullptr);
    EXPECT_NEAR(Object::PointerCastTo<Joint3D>(tight_inst)->GetJointPosition(), 3.0, 1.0e-6);
    tight_inst->SetSceneInstance(mid_tight);
    ASSERT_TRUE(tight_inst->SetPropertyOverride(NodePath("."), "joint_position", 2.0));
    ASSERT_TRUE(tight_inst->ClearPropertyOverride(NodePath("."), "joint_position"));
    EXPECT_NEAR(Object::PointerCastTo<Joint3D>(tight_inst)->GetJointPosition(), 3.0, 1.0e-6);
    Object::Delete(tight_inst);

    // 3. Mid variant changing only Continuous -> Revolute (keeping default [-1, 1] limits): all agree on 1.0.
    {
        Node* def_node = base_scene->Instantiate();
        ASSERT_NE(def_node, nullptr);
        def_node->SetSceneInstance(base_scene);
        ASSERT_TRUE(def_node->SetPropertyOverride(NodePath("."), "joint_type", JointType::Revolute));
        auto packed_def = MakeRef<PackedScene>();
        ASSERT_TRUE(packed_def->Pack(def_node));
        ASSERT_TRUE(ResourceSaver::Save(packed_def, mid_default_path));
        Object::Delete(def_node);
    }
    auto mid_default = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(mid_default_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(mid_default.IsValid());
    EXPECT_NEAR(mid_default->GetInheritedProperty(NodePath("."), "joint_position").convert<double>(), 1.0, 1.0e-6);
    Node* def_inst = mid_default->Instantiate();
    ASSERT_NE(def_inst, nullptr);
    EXPECT_NEAR(Object::PointerCastTo<Joint3D>(def_inst)->GetJointPosition(), 1.0, 1.0e-6);
    Object::Delete(def_inst);
}

TEST_F(TestResourceFormatScene, p13d_v1_loader_rejects_instance_with_properties_and_resolves_root_overrides) {
    using namespace gobot;

    const std::string base_path = "res://p13d_v1_inst_props_base.jscn";
    const std::string bad_v1_path = "res://p13d_v1_inst_props_rejected.jscn";
    const std::string legacy_v3_path = "res://p13d_v3_inst_props_rejected.jscn";
    const std::string good_v1_path = "res://p13d_v1_inst_overrides_ok.jscn";

    {
        auto* joint = Object::New<Joint3D>();
        joint->SetName("Joint");
        joint->SetJointType(JointType::Continuous);
        joint->SetLowerLimit(-1.0);
        joint->SetUpperLimit(1.0);
        joint->SetJointPosition(5.0);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(joint));
        ASSERT_TRUE(ResourceSaver::Save(packed, base_path));
        Object::Delete(joint);
    }

    // 1. Hand-authored v1 scene with both "instance" and "properties" must be rejected cleanly.
    {
        const std::string bad_v1_json = R"JSON(
{
    "__VERSION__": 1,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [
        {
            "__ID__": "1_base",
            "__TYPE__": "PackedScene",
            "__PATH__": "res://p13d_v1_inst_props_base.jscn"
        }
    ],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        {
            "name": "JointInst",
            "parent": -1,
            "type": "Joint3D",
            "instance": "ExtResource(1_base)",
            "properties": {
                "joint_type": "Revolute",
                "lower_limit": 0.0,
                "upper_limit": 10.0
            }
        }
    ]
}
)JSON";
        std::ofstream out(project_settings.GlobalizePath(bad_v1_path),
                          std::ios::binary | std::ios::trunc);
        out << bad_v1_json;
    }

    auto bad_v1 = ResourceLoader::Load(bad_v1_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace);
    EXPECT_FALSE(bad_v1.IsValid());
    EXPECT_FALSE(ResourceCache::Has(bad_v1_path));

    // 2. Unmigrated legacy v3 scene with "instance" and "properties" is rejected by the v1 loader.
    {
        const std::string legacy_v3_json = R"JSON(
{
    "__VERSION__": 3,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [
        {
            "__ID__": "1_base",
            "__TYPE__": "PackedScene",
            "__PATH__": "res://p13d_v1_inst_props_base.jscn"
        }
    ],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        {
            "name": "JointInst",
            "parent": -1,
            "type": "Joint3D",
            "instance": "ExtResource(1_base)",
            "properties": {
                "joint_type": "Revolute",
                "lower_limit": 0.0,
                "upper_limit": 10.0
            }
        }
    ]
}
)JSON";
        std::ofstream out(project_settings.GlobalizePath(legacy_v3_path),
                          std::ios::binary | std::ios::trunc);
        out << legacy_v3_json;
    }
    EXPECT_FALSE(ResourceLoader::Load(legacy_v3_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace).IsValid());

    // 3. Canonical v1 scene with overrides["."] resolves Instantiate(), InheritedPropertyCache,
    //    and outer Revert consistently on joint_position=5.0.
    {
        const std::string good_v1_json = R"JSON(
{
    "__VERSION__": 1,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [
        {
            "__ID__": "1_base",
            "__TYPE__": "PackedScene",
            "__PATH__": "res://p13d_v1_inst_props_base.jscn"
        }
    ],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        {
            "name": "JointInst",
            "parent": -1,
            "type": "Joint3D",
            "instance": "ExtResource(1_base)",
            "overrides": {
                ".": {
                    "joint_type": "Revolute",
                    "lower_limit": 0.0,
                    "upper_limit": 10.0
                }
            }
        }
    ]
}
)JSON";
        std::ofstream out(project_settings.GlobalizePath(good_v1_path),
                          std::ios::binary | std::ios::trunc);
        out << good_v1_json;
    }

    auto loaded = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(good_v1_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(loaded.IsValid());
    EXPECT_NEAR(loaded->GetInheritedProperty(NodePath("."), "joint_position").convert<double>(), 5.0, 1.0e-6);

    Node* inst = loaded->Instantiate();
    ASSERT_NE(inst, nullptr);
    auto* joint_inst = Object::PointerCastTo<Joint3D>(inst);
    ASSERT_NE(joint_inst, nullptr);
    EXPECT_NEAR(joint_inst->GetJointPosition(), 5.0, 1.0e-6);

    inst->SetSceneInstance(loaded);
    ASSERT_TRUE(inst->SetPropertyOverride(NodePath("."), "joint_position", 6.0));
    EXPECT_NEAR(joint_inst->GetJointPosition(), 6.0, 1.0e-6);
    ASSERT_TRUE(inst->ClearPropertyOverride(NodePath("."), "joint_position"));
    EXPECT_NEAR(joint_inst->GetJointPosition(), 5.0, 1.0e-6);
    Object::Delete(inst);
}

TEST_F(TestResourceFormatScene, p14_jscn_round_trips_bool_vector_and_cleared_default_resource_slots) {
    using namespace gobot;

    const std::string base_path = "res://p14_bool_and_null_res_base.jscn";
    const std::string world_path = "res://p14_bool_and_null_res_world.jscn";

    // 1. Plain node: edit std::vector<bool> and clear non-null default Ref<Material> slots to null.
    {
        auto* probe = Object::New<P14SerializerContainerProbeNode>();
        probe->SetName("Probe");
        ASSERT_EQ(probe->GetMaterialSlots().size(), 2u);
        ASSERT_TRUE(probe->GetMaterialSlots()[0].IsValid());
        ASSERT_TRUE(probe->GetMaterialSlots()[1].IsValid());
        ASSERT_TRUE(probe->GetDefaultMaterial().IsValid());

        probe->SetFlags({false, true, false, true});
        auto slots = probe->GetMaterialSlots();
        slots[0] = Ref<Material>{};
        probe->SetMaterialSlots(slots);
        probe->SetDefaultMaterial(Ref<Material>{});

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(probe));
        ASSERT_TRUE(ResourceSaver::Save(packed, base_path));
        Object::Delete(probe);
    }

    // Verify JSON writes real booleans (not nulls) and explicit null for cleared resource slots.
    const Json saved_json = LoadJsonFile(project_settings.GlobalizePath(base_path));
    ASSERT_TRUE(saved_json.contains("__NODES__"));
    ASSERT_EQ(saved_json["__NODES__"].size(), 1u);
    const Json& props = saved_json["__NODES__"][0]["properties"];
    ASSERT_TRUE(props.contains("flags"));
    ASSERT_TRUE(props["flags"].is_array());
    ASSERT_EQ(props["flags"].size(), 4u);
    EXPECT_TRUE(props["flags"][0].is_boolean());
    EXPECT_FALSE(props["flags"][0].get<bool>());
    EXPECT_TRUE(props["flags"][1].is_boolean());
    EXPECT_TRUE(props["flags"][1].get<bool>());
    EXPECT_TRUE(props["flags"][2].is_boolean());
    EXPECT_FALSE(props["flags"][2].get<bool>());
    EXPECT_TRUE(props["flags"][3].is_boolean());
    EXPECT_TRUE(props["flags"][3].get<bool>());
    ASSERT_TRUE(props["material_slots"].is_array());
    ASSERT_EQ(props["material_slots"].size(), 2u);
    EXPECT_TRUE(props["material_slots"][0].is_null());
    EXPECT_FALSE(props["material_slots"][1].is_null());
    EXPECT_TRUE(props["default_material"].is_null());

    // Reload from disk: bool vector must match and cleared default material slots must stay null.
    auto reloaded_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(base_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(reloaded_scene.IsValid());
    Node* inst = reloaded_scene->Instantiate();
    ASSERT_NE(inst, nullptr);
    auto* reloaded_probe = Object::PointerCastTo<P14SerializerContainerProbeNode>(inst);
    ASSERT_NE(reloaded_probe, nullptr);
    EXPECT_EQ(reloaded_probe->GetFlags(), (std::vector<bool>{false, true, false, true}));
    ASSERT_EQ(reloaded_probe->GetMaterialSlots().size(), 2u);
    EXPECT_FALSE(reloaded_probe->GetMaterialSlots()[0].IsValid());
    EXPECT_TRUE(reloaded_probe->GetMaterialSlots()[1].IsValid());
    EXPECT_FALSE(reloaded_probe->GetDefaultMaterial().IsValid());

    // 2. Scene instance v4 override round-trip of std::vector<bool> and cleared resource array slot.
    reloaded_scene->SetPath(base_path, false);
    inst->SetSceneInstance(reloaded_scene);
    ASSERT_TRUE(inst->SetPropertyOverride(
            NodePath("."), "flags", Variant(std::vector<bool>{true, true, false})));
    ASSERT_TRUE(inst->SetPropertyOverride(
            NodePath("."),
            "material_slots",
            Variant(std::vector<Ref<Material>>{Ref<Material>{}, Ref<Material>{}})));

    auto world_packed = MakeRef<PackedScene>();
    ASSERT_TRUE(world_packed->Pack(inst, PackedScene::PackMode::Authoring));
    ASSERT_TRUE(ResourceSaver::Save(world_packed, world_path));
    Object::Delete(inst);

    auto world_reloaded = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(world_reloaded.IsValid());
    Node* world_inst = world_reloaded->Instantiate();
    ASSERT_NE(world_inst, nullptr);
    auto* world_probe = Object::PointerCastTo<P14SerializerContainerProbeNode>(world_inst);
    ASSERT_NE(world_probe, nullptr);
    EXPECT_EQ(world_probe->GetFlags(), (std::vector<bool>{true, true, false}));
    ASSERT_EQ(world_probe->GetMaterialSlots().size(), 2u);
    EXPECT_FALSE(world_probe->GetMaterialSlots()[0].IsValid());
    EXPECT_FALSE(world_probe->GetMaterialSlots()[1].IsValid());
    Object::Delete(world_inst);
}

TEST_F(TestResourceFormatScene, p21a2_v5_write_strict_parent_subpath_and_legacy_v4_migration) {
    using namespace gobot;

    // 1. Strict parent_subpath validation rejects ".." BEFORE simplification and rejects empty segments.
    NodePath normalized;
    EXPECT_TRUE(PackedScene::NormalizeLocalAttachmentParentSubpath(std::string("."), &normalized));
    EXPECT_EQ(normalized, NodePath("."));
    EXPECT_TRUE(PackedScene::NormalizeLocalAttachmentParentSubpath(std::string("Wrist"), &normalized));
    EXPECT_EQ(normalized, NodePath("Wrist"));
    EXPECT_TRUE(PackedScene::NormalizeLocalAttachmentParentSubpath(std::string("Pelvis/Arm/Wrist"), &normalized));
    EXPECT_EQ(normalized, NodePath("Pelvis/Arm/Wrist"));

    const std::vector<std::string> invalid_raw_paths = {
            "",
            "/",
            "/Wrist",
            "Wrist/",
            "Wrist//Link",
            "Arm/../Wrist",
            "../Wrist",
            "..",
            "./Wrist",
            "Wrist/.",
            "Wrist:fov_y",
            ":fov_y"
    };
    for (const auto& bad : invalid_raw_paths) {
        SCOPED_TRACE("raw parent_subpath: " + bad);
        EXPECT_FALSE(PackedScene::NormalizeLocalAttachmentParentSubpath(bad, &normalized));
    }
    EXPECT_FALSE(PackedScene::NormalizeLocalAttachmentParentSubpath(NodePath("Arm/../Wrist"), &normalized));
    EXPECT_FALSE(PackedScene::NormalizeLocalAttachmentParentSubpath(NodePath("./Wrist"), &normalized));
    EXPECT_FALSE(PackedScene::NormalizeLocalAttachmentParentSubpath(NodePath("/Wrist"), &normalized));
    EXPECT_FALSE(PackedScene::NormalizeLocalAttachmentParentSubpath(NodePath("Wrist:fov_y"), &normalized));
    EXPECT_TRUE(PackedScene::NormalizeLocalAttachmentParentSubpath(NodePath("."), &normalized));
    EXPECT_TRUE(PackedScene::NormalizeLocalAttachmentParentSubpath(NodePath("Pelvis/Wrist"), &normalized));

    // Build a simple Robot asset on disk.
    const std::string robot_path = "res://p21a2_robot.jscn";
    {
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        auto* wrist = Object::New<Node3D>();
        wrist->SetName("Wrist");
        robot->AddChild(wrist);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
        Object::Delete(robot);
    }
    auto robot_asset = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(robot_asset.IsValid());

    // 2. Scene with instance overrides ONLY (no local attachments) still writes __VERSION__: 5
    // without emitting 'parent_subpath'.
    const std::string overrides_only_world_path = "res://p21a2_overrides_only_world.jscn";
    {
        auto* world = Object::New<Node3D>();
        world->SetName("World");
        Node* inst = robot_asset->Instantiate();
        ASSERT_NE(inst, nullptr);
        inst->SetSceneInstance(robot_asset);
        world->AddChild(inst);
        ASSERT_TRUE(inst->SetPropertyOverride(NodePath("."), "position", Variant(Vector3(1.0, 2.0, 3.0))));

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(world));
        EXPECT_FALSE(packed->GetState()->HasLocalInstanceAttachments());
        ASSERT_TRUE(ResourceSaver::Save(packed, overrides_only_world_path));
        Object::Delete(world);
    }
    const Json overrides_only_json = LoadJsonFile(project_settings.GlobalizePath(overrides_only_world_path));
    EXPECT_EQ(overrides_only_json["__VERSION__"], kSceneDocumentCurrentVersion);
    ASSERT_EQ(overrides_only_json["__NODES__"].size(), 2u);
    EXPECT_FALSE(overrides_only_json["__NODES__"][1].contains("parent_subpath"));

    // 3. Scene with local attachments (under "." and under "Wrist") writes __VERSION__: 1.
    const std::string v1_world_path = "res://p21a2_v1_local_world.jscn";
    {
        auto* world = Object::New<Node3D>();
        world->SetName("World");
        Node* inst = robot_asset->Instantiate();
        ASSERT_NE(inst, nullptr);
        inst->SetSceneInstance(robot_asset);
        world->AddChild(inst);

        auto* root_tag = Object::New<Node3D>();
        root_tag->SetName("RootMarker");
        inst->AddChild(root_tag);

        Node* wrist = inst->GetNodeOrNull(NodePath("Wrist"));
        ASSERT_NE(wrist, nullptr);
        auto* cam = Object::New<Camera3D>();
        cam->SetName("RGBCamera");
        cam->SetFovy(static_cast<RealType>(63.0));
        wrist->AddChild(cam);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(world));
        EXPECT_TRUE(packed->GetState()->HasLocalInstanceAttachments());
        ASSERT_TRUE(ResourceSaver::Save(packed, v1_world_path));
        Object::Delete(world);
    }
    const Json v1_json = LoadJsonFile(project_settings.GlobalizePath(v1_world_path));
    EXPECT_EQ(v1_json["__VERSION__"], kSceneDocumentCurrentVersion);
    ASSERT_EQ(v1_json["__NODES__"].size(), 4u);
    EXPECT_EQ(v1_json["__NODES__"][2]["name"], "RGBCamera");
    EXPECT_EQ(v1_json["__NODES__"][2]["parent"], 1);
    EXPECT_EQ(v1_json["__NODES__"][2]["parent_subpath"], "Wrist");
    EXPECT_EQ(v1_json["__NODES__"][3]["name"], "RootMarker");
    EXPECT_EQ(v1_json["__NODES__"][3]["parent"], 1);
    EXPECT_EQ(v1_json["__NODES__"][3]["parent_subpath"], ".");

    // 4. Reject malformed v1 documents and non-v1 versions.
    auto write_and_expect_reject = [&](const std::string& name, const Json& doc) {
        const std::string path = "res://" + name + ".jscn";
        const std::string disk_path = project_settings.GlobalizePath(path);
        std::ofstream out(disk_path, std::ios::binary | std::ios::trunc);
        out << doc.dump(4);
        out.close();
        SCOPED_TRACE(name);
        EXPECT_FALSE(ResourceLoader::Load(
                path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore).IsValid());
    };

    // 4a. Non-v1 versions (3, 4, 5) are rejected directly.
    for (int non_v1 : {3, 4, 5}) {
        Json bad = v1_json;
        bad["__VERSION__"] = non_v1;
        write_and_expect_reject("p21a2_bad_non_v1_" + std::to_string(non_v1), bad);
    }
    // 4b. v1 with parent_subpath on root node.
    {
        Json bad = v1_json;
        bad["__NODES__"][0]["parent_subpath"] = ".";
        write_and_expect_reject("p21a2_bad_v1_root_subpath", bad);
    }
    // 4c. v1 with parent_subpath under non-instance parent.
    {
        Json bad = v1_json;
        bad["__NODES__"].push_back({
                {"type", "Node3D"},
                {"name", "BadLocal"},
                {"parent", 0},
                {"parent_subpath", "."},
                {"properties", Json::object()}
        });
        write_and_expect_reject("p21a2_bad_v1_non_instance_parent", bad);
    }
    // 4d. v1 child parented under instance missing parent_subpath.
    {
        Json bad = v1_json;
        bad["__NODES__"][3].erase("parent_subpath");
        write_and_expect_reject("p21a2_bad_v1_missing_subpath", bad);
    }
    // 4e. v1 invalid parent_subpath ("Arm/../Wrist" and non-string).
    {
        Json bad = v1_json;
        bad["__NODES__"][3]["parent_subpath"] = "Arm/../Wrist";
        write_and_expect_reject("p21a2_bad_v1_dotdot_subpath", bad);
    }
    {
        Json bad = v1_json;
        bad["__NODES__"][3]["parent_subpath"] = 123;
        write_and_expect_reject("p21a2_bad_v1_non_string_subpath", bad);
    }
}

TEST_F(TestResourceFormatScene, p21a2_pack_local_children_nested_instance_and_unresolved_attachment_slice) {
    using namespace gobot;

    const std::string robot_path = "res://p21a2_slice_robot.jscn";
    const std::string gripper_path = "res://p21a2_slice_gripper.jscn";
    const std::string ext_mat_path = "res://p21a2_slice_ext_mat.jres";
    const std::string world_path = "res://p21a2_slice_world.jscn";

    auto ext_mat = MakeRef<PBRMaterial3D>();
    ext_mat->SetRoughness(0.15f);
    ext_mat->SetPath(ext_mat_path, true);
    ASSERT_TRUE(ResourceSaver::Save(ext_mat, ext_mat_path));

    {
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        auto* wrist = Object::New<Node3D>();
        wrist->SetName("Wrist");
        robot->AddChild(wrist);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
        Object::Delete(robot);
    }
    {
        auto* gripper = Object::New<Node3D>();
        gripper->SetName("Gripper");
        auto* finger = Object::New<Node3D>();
        finger->SetName("Finger");
        gripper->AddChild(finger);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(gripper));
        ASSERT_TRUE(ResourceSaver::Save(packed, gripper_path));
        Object::Delete(gripper);
    }

    auto robot_asset = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    auto gripper_asset = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(gripper_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(robot_asset.IsValid());
    ASSERT_TRUE(gripper_asset.IsValid());

    // Build an unresolved local subtree (Mount -> LocalGripper[inst + unresolved raw_json override] + LocalMesh[ext_mat])
    // and slice it through PackedScene::SliceSubtreeState.
    Ref<PackedScene> sliced_unresolved;
    {
        auto* scratch_world = Object::New<Node3D>();
        scratch_world->SetName("Scratch");
        auto* mount = Object::New<Node3D>();
        mount->SetName("Mount");
        auto* local_mesh = Object::New<MeshInstance3D>();
        local_mesh->SetName("Housing");
        local_mesh->SetMaterial(ext_mat);
        mount->AddChild(local_mesh);

        Node* local_gripper = gripper_asset->Instantiate();
        ASSERT_NE(local_gripper, nullptr);
        local_gripper->SetSceneInstance(gripper_asset);
        ASSERT_TRUE(local_gripper->SetPropertyOverride(
                NodePath("Finger"), "position", Variant(Vector3(0.0, 0.2, 0.0))));
        Node* finger = local_gripper->GetNodeOrNull(NodePath("Finger"));
        ASSERT_NE(finger, nullptr);
        auto* tip = Object::New<Node3D>();
        tip->SetName("TipSensor");
        finger->AddChild(tip);
        mount->AddChild(local_gripper);
        scratch_world->AddChild(mount);

        auto scratch_packed = MakeRef<PackedScene>();
        ASSERT_TRUE(scratch_packed->Pack(scratch_world, PackedScene::PackMode::Authoring));
        Object::Delete(scratch_world);

        // Index 0 = Scratch, index 1 = Mount (subtree of 4 nodes: Mount, Housing, Gripper, TipSensor).
        ASSERT_EQ(scratch_packed->GetState()->GetNodeCount(), 5u);
        sliced_unresolved = PackedScene::SliceSubtreeState(*scratch_packed->GetState().Get(), 1);
        ASSERT_TRUE(sliced_unresolved.IsValid());
        ASSERT_EQ(sliced_unresolved->GetState()->GetNodeCount(), 4u);
        EXPECT_EQ(sliced_unresolved->GetState()->GetNodeData(0)->name, "Mount");
        EXPECT_EQ(sliced_unresolved->GetState()->GetNodeData(0)->parent, -1);
        EXPECT_TRUE(sliced_unresolved->GetState()->GetNodeData(0)->parent_subpath.IsEmpty());
        EXPECT_EQ(sliced_unresolved->GetState()->GetNodeData(1)->name, "Housing");
        EXPECT_EQ(sliced_unresolved->GetState()->GetNodeData(1)->parent, 0);
        EXPECT_EQ(sliced_unresolved->GetState()->GetNodeData(2)->name, "Gripper");
        EXPECT_EQ(sliced_unresolved->GetState()->GetNodeData(2)->parent, 0);
        EXPECT_TRUE(sliced_unresolved->GetState()->GetNodeData(2)->instance.IsValid());
        EXPECT_EQ(sliced_unresolved->GetState()->GetNodeData(3)->name, "TipSensor");
        EXPECT_EQ(sliced_unresolved->GetState()->GetNodeData(3)->parent, 2);
        EXPECT_EQ(sliced_unresolved->GetState()->GetNodeData(3)->parent_subpath, NodePath("Finger"));
    }

    // Attach both an active local camera AND the unresolved attachment to Robot.
    auto* world = Object::New<Node3D>();
    world->SetName("World");
    Node* robot_inst = robot_asset->Instantiate();
    ASSERT_NE(robot_inst, nullptr);
    robot_inst->SetSceneInstance(robot_asset);
    world->AddChild(robot_inst);

    Node* wrist = robot_inst->GetNodeOrNull(NodePath("Wrist"));
    ASSERT_NE(wrist, nullptr);
    auto* active_cam = Object::New<Camera3D>();
    active_cam->SetName("ActiveCam");
    wrist->AddChild(active_cam);

    UnresolvedInstanceAttachment unresolved;
    unresolved.parent_subpath = NodePath("OldWrist");
    unresolved.node_name = "Mount";
    unresolved.node_type = "Node3D";
    unresolved.reason = UnresolvedAttachmentReason::MissingParent;
    unresolved.subtree = sliced_unresolved;
    const std::uint64_t assigned_id = robot_inst->AddUnresolvedInstanceAttachment(std::move(unresolved));
    EXPECT_NE(assigned_id, 0u);
    ASSERT_EQ(robot_inst->GetUnresolvedInstanceAttachments().size(), 1u);

    // PackMode::ExpandInstances must exclude unresolved attachments and flatten active local children.
    {
        auto expanded = MakeRef<PackedScene>();
        ASSERT_TRUE(expanded->Pack(world, PackedScene::PackMode::ExpandInstances));
        EXPECT_FALSE(expanded->GetState()->HasLocalInstanceAttachments());
        bool found_active_cam = false;
        bool found_unresolved_mount = false;
        for (std::size_t i = 0; i < expanded->GetState()->GetNodeCount(); ++i) {
            const auto* nd = expanded->GetState()->GetNodeData(i);
            if (nd->name == "ActiveCam") found_active_cam = true;
            if (nd->name == "Mount") found_unresolved_mount = true;
        }
        EXPECT_TRUE(found_active_cam);
        EXPECT_FALSE(found_unresolved_mount);
    }

    // PackMode::Authoring + Save writes both active local child and unresolved attachment verbatim,
    // including external resources referenced inside the unresolved subtree (Gripper + ext_mat).
    auto authoring = MakeRef<PackedScene>();
    ASSERT_TRUE(authoring->Pack(world, PackedScene::PackMode::Authoring));
    ASSERT_TRUE(ResourceSaver::Save(authoring, world_path));
    Object::Delete(world);

    const Json saved = LoadJsonFile(project_settings.GlobalizePath(world_path));
    EXPECT_EQ(saved["__VERSION__"], kSceneDocumentCurrentVersion);
    bool has_gripper_ext = false;
    bool has_mat_ext = false;
    for (const auto& ext : saved["__EXT_RESOURCES__"]) {
        if (ext["__PATH__"] == gripper_path) has_gripper_ext = true;
        if (ext["__PATH__"] == ext_mat_path) has_mat_ext = true;
    }
    EXPECT_TRUE(has_gripper_ext);
    EXPECT_TRUE(has_mat_ext);

    auto loaded_world = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(loaded_world.IsValid());
    // World, Robot, ActiveCam, Mount, Housing, Gripper, TipSensor = 7 nodes
    ASSERT_EQ(loaded_world->GetState()->GetNodeCount(), 7u);
    EXPECT_EQ(loaded_world->GetState()->GetNodeData(3)->name, "Mount");
    EXPECT_EQ(loaded_world->GetState()->GetNodeData(3)->parent, 1);
    EXPECT_EQ(loaded_world->GetState()->GetNodeData(3)->parent_subpath, NodePath("OldWrist"));
    EXPECT_EQ(loaded_world->GetState()->GetNodeData(6)->name, "TipSensor");
    EXPECT_EQ(loaded_world->GetState()->GetNodeData(6)->parent, 5);
    EXPECT_EQ(loaded_world->GetState()->GetNodeData(6)->parent_subpath, NodePath("Finger"));

    loaded_world.Reset();
    authoring.Reset();
    sliced_unresolved.Reset();
    robot_asset.Reset();
    gripper_asset.Reset();
    ext_mat.Reset();
}

TEST_F(TestResourceFormatScene, p21a2_inherited_property_cache_local_attachments_and_conflict_reservation) {
    using namespace gobot;

    const std::string robot_path = "res://p21a2_cache_robot.jscn";
    const std::string gripper_path = "res://p21a2_cache_gripper.jscn";
    const std::string world_path = "res://p21a2_cache_world.jscn";

    {
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        auto* wrist = Object::New<Node3D>();
        wrist->SetName("Wrist");
        auto* inherited_cam = Object::New<Camera3D>();
        inherited_cam->SetName("BuiltinCam");
        inherited_cam->SetFovy(static_cast<RealType>(40.0));
        wrist->AddChild(inherited_cam);
        robot->AddChild(wrist);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
        Object::Delete(robot);
    }
    {
        auto* gripper = Object::New<Node3D>();
        gripper->SetName("Gripper");
        auto* finger = Object::New<Camera3D>();
        finger->SetName("FingerCam");
        finger->SetFovy(static_cast<RealType>(70.0));
        gripper->AddChild(finger);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(gripper));
        ASSERT_TRUE(ResourceSaver::Save(packed, gripper_path));
        Object::Delete(gripper);
    }

    auto robot_asset = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    auto gripper_asset = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(gripper_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(robot_asset.IsValid());
    ASSERT_TRUE(gripper_asset.IsValid());

    // Build a v5 SceneState containing:
    // - valid local camera Wrist/RGBCamera (fov_y = 55)
    // - valid local nested instance Wrist/Gripper with FingerCam override (fov_y = 82) + local child TipCam (fov_y = 33)
    // - MissingParent local camera MissingLink/GhostCam
    // - NameConflict with inherited Wrist/BuiltinCam (fov_y = 99 -> must NOT overwrite inherited 40!)
    // - Two duplicate local attachments both targeting Wrist/DupCam (51 then 89 -> first wins via reservation!)
    Json world_doc = {
            {"__VERSION__", kSceneDocumentCurrentVersion},
            {"__META_TYPE__", "SCENE"},
            {"__TYPE__", "PackedScene"},
            {"__EXT_RESOURCES__", Json::array({
                    {{"__ID__", "1_robot"}, {"__PATH__", robot_path}, {"__TYPE__", "PackedScene"}},
                    {{"__ID__", "2_gripper"}, {"__PATH__", gripper_path}, {"__TYPE__", "PackedScene"}}
            })},
            {"__SUB_RESOURCES__", Json::array()},
            {"__NODES__", Json::array({
                    {{"type", "Node3D"}, {"name", "World"}, {"parent", -1}, {"properties", Json::object()}},
                    {{"type", "Node3D"}, {"name", "Robot"}, {"parent", 0}, {"instance", "ExtResource(1_robot)"}},
                    {{"type", "Camera3D"}, {"name", "RGBCamera"}, {"parent", 1}, {"parent_subpath", "Wrist"},
                     {"properties", {{"fov_y", 55.0}}}},
                    {{"type", "Node3D"}, {"name", "Gripper"}, {"parent", 1}, {"parent_subpath", "Wrist"},
                     {"instance", "ExtResource(2_gripper)"},
                     {"overrides", {{"FingerCam", {{"fov_y", 82.0}}}}}},
                    {{"type", "Camera3D"}, {"name", "TipCam"}, {"parent", 3}, {"parent_subpath", "FingerCam"},
                     {"properties", {{"fov_y", 33.0}}}},
                    {{"type", "Camera3D"}, {"name", "GhostCam"}, {"parent", 1}, {"parent_subpath", "MissingLink"},
                     {"properties", {{"fov_y", 44.0}}}},
                    {{"type", "Camera3D"}, {"name", "BuiltinCam"}, {"parent", 1}, {"parent_subpath", "Wrist"},
                     {"properties", {{"fov_y", 99.0}}}},
                    {{"type", "Camera3D"}, {"name", "DupCam"}, {"parent", 1}, {"parent_subpath", "Wrist"},
                     {"properties", {{"fov_y", 51.0}}}},
                    {{"type", "Camera3D"}, {"name", "DupCam"}, {"parent", 1}, {"parent_subpath", "Wrist"},
                     {"properties", {{"fov_y", 89.0}}}}
            })}
    };
    {
        std::ofstream out(project_settings.GlobalizePath(world_path), std::ios::binary | std::ios::trunc);
        out << world_doc.dump(4);
    }

    auto world_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(world_scene.IsValid());

    Variant val;
    // Valid local camera
    EXPECT_TRUE(world_scene->HasNodePath(NodePath("Robot/Wrist/RGBCamera")));
    ASSERT_TRUE(world_scene->TryGetInheritedProperty(NodePath("Robot/Wrist/RGBCamera"), "fov_y", &val));
    EXPECT_NEAR(val.convert<RealType>(), static_cast<RealType>(55.0), CMP_EPSILON);

    // Valid local nested instance + override + nested local child
    EXPECT_TRUE(world_scene->HasNodePath(NodePath("Robot/Wrist/Gripper/FingerCam")));
    ASSERT_TRUE(world_scene->TryGetInheritedProperty(NodePath("Robot/Wrist/Gripper/FingerCam"), "fov_y", &val));
    EXPECT_NEAR(val.convert<RealType>(), static_cast<RealType>(82.0), CMP_EPSILON);
    EXPECT_TRUE(world_scene->HasNodePath(NodePath("Robot/Wrist/Gripper/FingerCam/TipCam")));
    ASSERT_TRUE(world_scene->TryGetInheritedProperty(NodePath("Robot/Wrist/Gripper/FingerCam/TipCam"), "fov_y", &val));
    EXPECT_NEAR(val.convert<RealType>(), static_cast<RealType>(33.0), CMP_EPSILON);

    // MissingParent excluded from cache
    EXPECT_FALSE(world_scene->HasNodePath(NodePath("Robot/MissingLink/GhostCam")));

    // NameConflict with inherited sibling must NOT overwrite inherited BuiltinCam (40)
    ASSERT_TRUE(world_scene->TryGetInheritedProperty(NodePath("Robot/Wrist/BuiltinCam"), "fov_y", &val));
    EXPECT_NEAR(val.convert<RealType>(), static_cast<RealType>(40.0), CMP_EPSILON);

    // Duplicate local attachments: first entry (51) reserves slot and wins over second (89)
    EXPECT_TRUE(world_scene->HasNodePath(NodePath("Robot/Wrist/DupCam")));
    ASSERT_TRUE(world_scene->TryGetInheritedProperty(NodePath("Robot/Wrist/DupCam"), "fov_y", &val));
    EXPECT_NEAR(val.convert<RealType>(), static_cast<RealType>(51.0), CMP_EPSILON);
}

TEST_F(TestResourceFormatScene, p21a3_local_children_nested_instance_sibling_isolation_and_two_level_round_trip) {
    using namespace gobot;

    const std::string robot_path = "res://p21a3_robot.jscn";
    const std::string gripper_path = "res://p21a3_gripper.jscn";
    const std::string world_path = "res://p21a3_world.jscn";
    const std::string stage_path = "res://p21a3_stage.jscn";

    {
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        auto* wrist = Object::New<Node3D>();
        wrist->SetName("Wrist");
        robot->AddChild(wrist);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
        Object::Delete(robot);
    }
    {
        auto* gripper = Object::New<Node3D>();
        gripper->SetName("Gripper");
        auto* finger = Object::New<Node3D>();
        finger->SetName("Finger");
        finger->SetPosition(Vector3(0.1, 0.0, 0.0));
        gripper->AddChild(finger);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(gripper));
        ASSERT_TRUE(ResourceSaver::Save(packed, gripper_path));
        Object::Delete(gripper);
    }

    auto robot_asset = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    auto gripper_asset = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(gripper_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(robot_asset.IsValid());
    ASSERT_TRUE(gripper_asset.IsValid());

    // Build World with RobotA (with local subtree, root local child, and local nested Gripper)
    // and untouched sibling RobotB.
    {
        auto* world = Object::New<Node3D>();
        world->SetName("World");

        Node* robot_a = robot_asset->Instantiate();
        ASSERT_NE(robot_a, nullptr);
        robot_a->SetName("RobotA");
        robot_a->SetSceneInstance(robot_asset);
        world->AddChild(robot_a);

        Node* robot_b = robot_asset->Instantiate();
        ASSERT_NE(robot_b, nullptr);
        robot_b->SetName("RobotB");
        robot_b->SetSceneInstance(robot_asset);
        world->AddChild(robot_b);

        // Local child directly under instance root (parent_subpath = ".")
        auto* root_tag = Object::New<Node3D>();
        root_tag->SetName("RootTag");
        root_tag->SetPosition(Vector3(0.0, 0.0, 1.25));
        robot_a->AddChild(root_tag);

        // Local subtree under Wrist: Mount -> RGBCamera
        Node* wrist_a = robot_a->GetNodeOrNull(NodePath("Wrist"));
        ASSERT_NE(wrist_a, nullptr);
        auto* mount = Object::New<Node3D>();
        mount->SetName("Mount");
        mount->SetPosition(Vector3(0.2, 0.3, 0.4));
        auto* cam = Object::New<Camera3D>();
        cam->SetName("RGBCamera");
        cam->SetFovy(static_cast<RealType>(64.0));
        mount->AddChild(cam);
        wrist_a->AddChild(mount);

        // Local nested instance Gripper with its own override AND its own local child TipSensor
        Node* gripper = gripper_asset->Instantiate();
        ASSERT_NE(gripper, nullptr);
        gripper->SetName("Gripper");
        gripper->SetSceneInstance(gripper_asset);
        ASSERT_TRUE(gripper->SetPropertyOverride(
                NodePath("Finger"), "position", Variant(Vector3(0.5, 0.25, 0.0))));
        Node* finger = gripper->GetNodeOrNull(NodePath("Finger"));
        ASSERT_NE(finger, nullptr);
        auto* tip = Object::New<Camera3D>();
        tip->SetName("TipSensor");
        tip->SetFovy(static_cast<RealType>(48.0));
        finger->AddChild(tip);
        wrist_a->AddChild(gripper);

        auto world_packed = MakeRef<PackedScene>();
        ASSERT_TRUE(world_packed->Pack(world, PackedScene::PackMode::Authoring));
        ASSERT_TRUE(ResourceSaver::Save(world_packed, world_path));
        Object::Delete(world);
    }

    // Reload World and verify full instantiation + ownership predicates + sibling isolation.
    auto loaded_world = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(loaded_world.IsValid());
    Node* world_root = loaded_world->Instantiate();
    ASSERT_NE(world_root, nullptr);

    Node* robot_a = world_root->GetNodeOrNull(NodePath("RobotA"));
    Node* robot_b = world_root->GetNodeOrNull(NodePath("RobotB"));
    ASSERT_NE(robot_a, nullptr);
    ASSERT_NE(robot_b, nullptr);
    EXPECT_TRUE(robot_a->GetUnresolvedInstanceAttachments().empty());
    EXPECT_TRUE(robot_b->GetUnresolvedInstanceAttachments().empty());

    // Sibling RobotB must be completely untouched.
    EXPECT_EQ(robot_b->GetNodeOrNull(NodePath("RootTag")), nullptr);
    EXPECT_EQ(robot_b->GetNodeOrNull(NodePath("Wrist/Mount")), nullptr);
    EXPECT_EQ(robot_b->GetNodeOrNull(NodePath("Wrist/Gripper")), nullptr);

    auto* restored_root_tag = Object::PointerCastTo<Node3D>(robot_a->GetNodeOrNull(NodePath("RootTag")));
    auto* restored_mount = Object::PointerCastTo<Node3D>(robot_a->GetNodeOrNull(NodePath("Wrist/Mount")));
    auto* restored_cam = Object::PointerCastTo<Camera3D>(robot_a->GetNodeOrNull(NodePath("Wrist/Mount/RGBCamera")));
    Node* restored_gripper = robot_a->GetNodeOrNull(NodePath("Wrist/Gripper"));
    auto* restored_finger = Object::PointerCastTo<Node3D>(robot_a->GetNodeOrNull(NodePath("Wrist/Gripper/Finger")));
    auto* restored_tip = Object::PointerCastTo<Camera3D>(robot_a->GetNodeOrNull(NodePath("Wrist/Gripper/Finger/TipSensor")));
    ASSERT_NE(restored_root_tag, nullptr);
    ASSERT_NE(restored_mount, nullptr);
    ASSERT_NE(restored_cam, nullptr);
    ASSERT_NE(restored_gripper, nullptr);
    ASSERT_NE(restored_finger, nullptr);
    ASSERT_NE(restored_tip, nullptr);

    EXPECT_TRUE(restored_root_tag->GetPosition().isApprox(Vector3(0.0, 0.0, 1.25), 1.0e-5));
    EXPECT_TRUE(restored_mount->GetPosition().isApprox(Vector3(0.2, 0.3, 0.4), 1.0e-5));
    EXPECT_NEAR(restored_cam->GetFovy(), static_cast<RealType>(64.0), CMP_EPSILON);
    EXPECT_TRUE(restored_finger->GetPosition().isApprox(Vector3(0.5, 0.25, 0.0), 1.0e-5));
    EXPECT_NEAR(restored_tip->GetFovy(), static_cast<RealType>(48.0), CMP_EPSILON);

    // Ownership predicates after disk round-trip match the six-category truth table.
    EXPECT_TRUE(Node::IsLocalChildInsideSceneInstance(restored_root_tag, world_root));
    EXPECT_TRUE(Node::IsLocalChildInsideSceneInstance(restored_mount, world_root));
    EXPECT_TRUE(Node::IsLocalChildInsideSceneInstance(restored_cam, world_root));
    EXPECT_EQ(Node::FindOwningSceneInstance(restored_cam, world_root), nullptr);
    EXPECT_TRUE(Node::IsLocalChildInsideSceneInstance(restored_gripper, world_root));
    EXPECT_EQ(Node::FindOwningSceneInstance(restored_gripper, world_root), restored_gripper);
    EXPECT_TRUE(Node::IsInheritedSceneInstanceNode(restored_finger, world_root));
    EXPECT_EQ(Node::FindOwningSceneInstance(restored_finger, world_root), restored_gripper);
    EXPECT_TRUE(restored_gripper->HasPropertyOverride(NodePath("Finger"), "position"));
    EXPECT_TRUE(robot_a->GetPropertyOverrides().empty());
    EXPECT_TRUE(Node::IsLocalChildInsideSceneInstance(restored_tip, world_root));
    EXPECT_EQ(Node::FindOwningSceneInstance(restored_tip, world_root), nullptr);
    Object::Delete(world_root);

    // Two-level nested scene: Stage instances World and overrides both RobotA's local camera
    // and RobotA's local Gripper finger!
    {
        auto* stage = Object::New<Node3D>();
        stage->SetName("Stage");
        Node* world_inst = loaded_world->Instantiate();
        ASSERT_NE(world_inst, nullptr);
        world_inst->SetName("WorldInst");
        world_inst->SetSceneInstance(loaded_world);
        stage->AddChild(world_inst);

        ASSERT_TRUE(world_inst->SetPropertyOverride(
                NodePath("RobotA/Wrist/Mount/RGBCamera"), "fov_y", Variant(static_cast<RealType>(91.0))));
        ASSERT_TRUE(world_inst->SetPropertyOverride(
                NodePath("RobotA/Wrist/Gripper/Finger"), "position", Variant(Vector3(0.8, 0.0, 0.0))));

        auto stage_packed = MakeRef<PackedScene>();
        ASSERT_TRUE(stage_packed->Pack(stage, PackedScene::PackMode::Authoring));
        ASSERT_TRUE(ResourceSaver::Save(stage_packed, stage_path));
        Object::Delete(stage);
    }

    auto loaded_stage = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(stage_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(loaded_stage.IsValid());
    Node* stage_root = loaded_stage->Instantiate();
    ASSERT_NE(stage_root, nullptr);

    Node* stage_world_inst = stage_root->GetNodeOrNull(NodePath("WorldInst"));
    auto* stage_cam = Object::PointerCastTo<Camera3D>(
            stage_root->GetNodeOrNull(NodePath("WorldInst/RobotA/Wrist/Mount/RGBCamera")));
    auto* stage_finger = Object::PointerCastTo<Node3D>(
            stage_root->GetNodeOrNull(NodePath("WorldInst/RobotA/Wrist/Gripper/Finger")));
    ASSERT_NE(stage_world_inst, nullptr);
    ASSERT_NE(stage_cam, nullptr);
    ASSERT_NE(stage_finger, nullptr);
    EXPECT_NEAR(stage_cam->GetFovy(), static_cast<RealType>(91.0), CMP_EPSILON);
    EXPECT_TRUE(stage_finger->GetPosition().isApprox(Vector3(0.8, 0.0, 0.0), 1.0e-5));
    EXPECT_EQ(Node::FindOwningSceneInstance(stage_cam, stage_root), stage_world_inst);
    EXPECT_EQ(Node::FindOwningSceneInstance(stage_finger, stage_root), stage_world_inst);
    Object::Delete(stage_root);
}

TEST_F(TestResourceFormatScene, p21a3_failed_mounts_never_instantiate_and_paired_bulk_restore_lifecycle) {
    using namespace gobot;

    const std::string host_path = "res://p21a3_probe_host.jscn";
    const std::string valid_nested_path = "res://p21a3_probe_valid_nested.jscn";
    const std::string failed_nested_path = "res://p21a3_probe_failed_nested.jscn";
    const std::string world_path = "res://p21a3_probe_world.jscn";
    const std::string resaved_world_path = "res://p21a3_probe_world_resaved.jscn";

    // Host scene: Robot -> Wrist -> (HostProbe, BuiltinCam)
    {
        auto* host = Object::New<Node3D>();
        host->SetName("Robot");
        auto* wrist = Object::New<Node3D>();
        wrist->SetName("Wrist");
        auto* host_probe = Object::New<P21LifecycleProbeNode>();
        host_probe->SetName("HostProbe");
        host_probe->SetTag("host");
        auto* builtin_cam = Object::New<Camera3D>();
        builtin_cam->SetName("BuiltinCam");
        builtin_cam->SetFovy(static_cast<RealType>(42.0));
        wrist->AddChild(host_probe);
        wrist->AddChild(builtin_cam);
        host->AddChild(wrist);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(host));
        ASSERT_TRUE(ResourceSaver::Save(packed, host_path));
        Object::Delete(host);
    }

    // Valid nested scene: ValidGripper -> GripperProbe
    {
        auto* valid_gripper = Object::New<Node3D>();
        valid_gripper->SetName("ValidGripper");
        auto* gripper_probe = Object::New<P21LifecycleProbeNode>();
        gripper_probe->SetName("GripperProbe");
        gripper_probe->SetTag("valid_nested");
        valid_gripper->AddChild(gripper_probe);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(valid_gripper));
        ASSERT_TRUE(ResourceSaver::Save(packed, valid_nested_path));
        Object::Delete(valid_gripper);
    }

    // Failed nested scene: MUST NEVER BE INSTANTIATED when mounted under a missing parent!
    {
        auto* failed_gripper = Object::New<Node3D>();
        failed_gripper->SetName("FailedGripper");
        auto* failed_probe = Object::New<P21LifecycleProbeNode>();
        failed_probe->SetName("FailedInstProbe");
        failed_probe->SetTag("must_not_run");
        failed_gripper->AddChild(failed_probe);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(failed_gripper));
        ASSERT_TRUE(ResourceSaver::Save(packed, failed_nested_path));
        Object::Delete(failed_gripper);
    }

    // Write World v5 with:
    // - 1 valid local nested instance (ValidGripper with override + its own local probe ValidLocalProbe)
    // - 1 MissingParent local nested instance (FailedGripper under MissingLink)
    // - 1 NameConflict with inherited BuiltinCam (ConflictProbe)
    // - 2 duplicate local mounts targeting Wrist/DupProbe (first valid, second NameConflict)
    Json world_doc = {
            {"__VERSION__", kSceneDocumentCurrentVersion},
            {"__META_TYPE__", "SCENE"},
            {"__TYPE__", "PackedScene"},
            {"__EXT_RESOURCES__", Json::array({
                    {{"__ID__", "1_host"}, {"__PATH__", host_path}, {"__TYPE__", "PackedScene"}},
                    {{"__ID__", "2_valid"}, {"__PATH__", valid_nested_path}, {"__TYPE__", "PackedScene"}},
                    {{"__ID__", "3_failed"}, {"__PATH__", failed_nested_path}, {"__TYPE__", "PackedScene"}}
            })},
            {"__SUB_RESOURCES__", Json::array()},
            {"__NODES__", Json::array({
                    {{"type", "Node3D"}, {"name", "World"}, {"parent", -1}, {"properties", Json::object()}},
                    {{"type", "Node3D"}, {"name", "Robot"}, {"parent", 0}, {"instance", "ExtResource(1_host)"},
                     {"overrides", {{"Wrist/HostProbe", {{"tag", "host_overridden"}}}}}},
                    {{"type", "Node3D"}, {"name", "ValidGripper"}, {"parent", 1}, {"parent_subpath", "Wrist"},
                     {"instance", "ExtResource(2_valid)"},
                     {"overrides", {{"GripperProbe", {{"tag", "gripper_overridden"}}}}}},
                    {{"type", "P21LifecycleProbeNode"}, {"name", "ValidLocalProbe"}, {"parent", 2},
                     {"parent_subpath", "GripperProbe"}, {"properties", {{"tag", "valid_local"}}}},
                    {{"type", "Node3D"}, {"name", "FailedGripper"}, {"parent", 1}, {"parent_subpath", "MissingLink"},
                     {"instance", "ExtResource(3_failed)"}},
                    {{"type", "P21LifecycleProbeNode"}, {"name", "BuiltinCam"}, {"parent", 1},
                     {"parent_subpath", "Wrist"}, {"properties", {{"tag", "conflict_with_inherited"}}}},
                    {{"type", "P21LifecycleProbeNode"}, {"name", "DupProbe"}, {"parent", 1},
                     {"parent_subpath", "Wrist"}, {"properties", {{"tag", "first_wins"}}}},
                    {{"type", "P21LifecycleProbeNode"}, {"name", "DupProbe"}, {"parent", 1},
                     {"parent_subpath", "Wrist"}, {"properties", {{"tag", "second_conflicts"}}}}
            })}
    };
    {
        std::ofstream out(project_settings.GlobalizePath(world_path), std::ios::binary | std::ios::trunc);
        out << world_doc.dump(4);
    }

    auto loaded_world = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(loaded_world.IsValid());

    // Reset static lifecycle counters right before Instantiate().
    P21LifecycleProbeNode::s_constructed_count = 0;
    P21LifecycleProbeNode::s_on_instantiated_count = 0;

    Node* world_root = loaded_world->Instantiate();
    ASSERT_NE(world_root, nullptr);

    // Exactly 4 valid P21LifecycleProbeNode objects should be constructed:
    // HostProbe, GripperProbe, ValidLocalProbe, and the first DupProbe.
    // The 3 failed mounts (FailedInstProbe, conflicting BuiltinCam, second DupProbe) MUST NOT be constructed!
    EXPECT_EQ(P21LifecycleProbeNode::s_constructed_count, 4);
    EXPECT_EQ(P21LifecycleProbeNode::s_on_instantiated_count, 4);

    Node* robot = world_root->GetNodeOrNull(NodePath("Robot"));
    ASSERT_NE(robot, nullptr);

    auto* host_probe = Object::PointerCastTo<P21LifecycleProbeNode>(robot->GetNodeOrNull(NodePath("Wrist/HostProbe")));
    auto* gripper_probe = Object::PointerCastTo<P21LifecycleProbeNode>(
            robot->GetNodeOrNull(NodePath("Wrist/ValidGripper/GripperProbe")));
    auto* valid_local_probe = Object::PointerCastTo<P21LifecycleProbeNode>(
            robot->GetNodeOrNull(NodePath("Wrist/ValidGripper/GripperProbe/ValidLocalProbe")));
    auto* first_dup = Object::PointerCastTo<P21LifecycleProbeNode>(robot->GetNodeOrNull(NodePath("Wrist/DupProbe")));
    auto* inherited_cam = Object::PointerCastTo<Camera3D>(robot->GetNodeOrNull(NodePath("Wrist/BuiltinCam")));
    ASSERT_NE(host_probe, nullptr);
    ASSERT_NE(gripper_probe, nullptr);
    ASSERT_NE(valid_local_probe, nullptr);
    ASSERT_NE(first_dup, nullptr);
    ASSERT_NE(inherited_cam, nullptr);

    EXPECT_EQ(host_probe->GetTag(), "host_overridden");
    EXPECT_EQ(gripper_probe->GetTag(), "gripper_overridden");
    EXPECT_EQ(valid_local_probe->GetTag(), "valid_local");
    EXPECT_EQ(first_dup->GetTag(), "first_wins");
    EXPECT_NEAR(inherited_cam->GetFovy(), static_cast<RealType>(42.0), CMP_EPSILON);

    // Strictly paired 1:1 Before/After bulk restore notifications:
    // - host_probe participates in host's bulk restore once: before==1, after==1
    // - gripper_probe participates in ValidGripper's bulk restore once (NOT host's!): before==1, after==1
    // - valid_local_probe and first_dup are local nodes, never receive unmatched After: before==0, after==0
    EXPECT_EQ(host_probe->before_bulk_count, 1);
    EXPECT_EQ(host_probe->after_bulk_count, 1);
    EXPECT_EQ(gripper_probe->before_bulk_count, 1);
    EXPECT_EQ(gripper_probe->after_bulk_count, 1);
    EXPECT_EQ(valid_local_probe->before_bulk_count, 0);
    EXPECT_EQ(valid_local_probe->after_bulk_count, 0);
    EXPECT_EQ(first_dup->before_bulk_count, 0);
    EXPECT_EQ(first_dup->after_bulk_count, 0);

    // Exactly 3 unresolved attachments preserved on Robot in document order.
    const auto& unresolved = robot->GetUnresolvedInstanceAttachments();
    ASSERT_EQ(unresolved.size(), 3u);
    EXPECT_EQ(unresolved[0].reason, UnresolvedAttachmentReason::MissingParent);
    EXPECT_EQ(unresolved[0].node_name, "FailedGripper");
    EXPECT_EQ(unresolved[0].parent_subpath, NodePath("MissingLink"));
    EXPECT_EQ(unresolved[1].reason, UnresolvedAttachmentReason::NameConflict);
    EXPECT_EQ(unresolved[1].node_name, "BuiltinCam");
    EXPECT_EQ(unresolved[2].reason, UnresolvedAttachmentReason::NameConflict);
    EXPECT_EQ(unresolved[2].node_name, "DupProbe");

    // Re-saving in Authoring mode preserves all 3 unresolved attachments losslessly across reload.
    {
        auto resaved = MakeRef<PackedScene>();
        ASSERT_TRUE(resaved->Pack(world_root, PackedScene::PackMode::Authoring));
        ASSERT_TRUE(ResourceSaver::Save(resaved, resaved_world_path));
    }
    Object::Delete(world_root);

    auto reloaded_again = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(resaved_world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(reloaded_again.IsValid());
    P21LifecycleProbeNode::s_constructed_count = 0;
    Node* world_root_2 = reloaded_again->Instantiate();
    ASSERT_NE(world_root_2, nullptr);
    EXPECT_EQ(P21LifecycleProbeNode::s_constructed_count, 4);
    Node* robot_2 = world_root_2->GetNodeOrNull(NodePath("Robot"));
    ASSERT_NE(robot_2, nullptr);
    ASSERT_EQ(robot_2->GetUnresolvedInstanceAttachments().size(), 3u);
    EXPECT_EQ(robot_2->GetUnresolvedInstanceAttachments()[0].node_name, "FailedGripper");
    EXPECT_EQ(robot_2->GetUnresolvedInstanceAttachments()[1].node_name, "BuiltinCam");
    EXPECT_EQ(robot_2->GetUnresolvedInstanceAttachments()[2].node_name, "DupProbe");
    Object::Delete(world_root_2);

    // Cyclic in-memory PackedScene dependency must fail cleanly without stack overflow.
    auto cycle_a = MakeRef<PackedScene>();
    auto cycle_b = MakeRef<PackedScene>();
    SceneState::NodeData node_a;
    node_a.type = "Node3D";
    node_a.name = "A";
    node_a.parent = -1;
    node_a.instance = cycle_b;
    cycle_a->GetState()->AddNode(node_a);

    SceneState::NodeData node_b;
    node_b.type = "Node3D";
    node_b.name = "B";
    node_b.parent = -1;
    node_b.instance = cycle_a;
    cycle_b->GetState()->AddNode(node_b);

    EXPECT_EQ(cycle_a->Instantiate(), nullptr);
    cycle_a->GetState()->Clear();
    cycle_b->GetState()->Clear();
}

TEST_F(TestResourceFormatScene, p21a3_motion_mode_robot_with_local_children_and_nested_motion_gripper_zero_double_offset) {
    using namespace gobot;

    const std::string arm_path = "res://p21a3_motion_arm.jscn";
    const std::string gripper_path = "res://p21a3_motion_gripper.jscn";
    const std::string world_path = "res://p21a3_motion_world.jscn";

    // Source Arm saved in Motion mode with prismatic joint displaced by +0.4 along +X.
    {
        auto* arm = Object::New<Robot3D>();
        arm->SetName("Arm");
        auto* joint = Object::New<Joint3D>();
        joint->SetName("ArmJoint");
        joint->SetJointType(JointType::Prismatic);
        joint->SetAxis(Vector3(1.0, 0.0, 0.0));
        joint->SetLowerLimit(static_cast<RealType>(-2.0));
        joint->SetUpperLimit(static_cast<RealType>(2.0));
        joint->SetMotionReferencePosition(static_cast<RealType>(0.0));
        arm->AddChild(joint);

        auto* wrist = Object::New<Link3D>();
        wrist->SetName("WristLink");
        wrist->SetPosition(Vector3(1.0, 0.0, 0.0));
        joint->AddChild(wrist);

        arm->SetMode(RobotMode::Motion);
        joint->SetJointPosition(static_cast<RealType>(0.4));

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(arm));
        ASSERT_TRUE(ResourceSaver::Save(packed, arm_path));
        Object::Delete(arm);
    }

    // Source Gripper saved in Motion mode with prismatic finger displaced by +0.2 along +Y.
    {
        auto* gripper = Object::New<Robot3D>();
        gripper->SetName("Gripper");
        auto* finger_joint = Object::New<Joint3D>();
        finger_joint->SetName("FingerJoint");
        finger_joint->SetJointType(JointType::Prismatic);
        finger_joint->SetAxis(Vector3(0.0, 1.0, 0.0));
        finger_joint->SetLowerLimit(static_cast<RealType>(-1.0));
        finger_joint->SetUpperLimit(static_cast<RealType>(1.0));
        finger_joint->SetMotionReferencePosition(static_cast<RealType>(0.0));
        gripper->AddChild(finger_joint);

        auto* finger = Object::New<Link3D>();
        finger->SetName("FingerLink");
        finger->SetPosition(Vector3(0.0, 0.5, 0.0));
        finger_joint->AddChild(finger);

        gripper->SetMode(RobotMode::Motion);
        finger_joint->SetJointPosition(static_cast<RealType>(0.2));

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(gripper));
        ASSERT_TRUE(ResourceSaver::Save(packed, gripper_path));
        Object::Delete(gripper);
    }

    auto arm_asset = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(arm_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    auto gripper_asset = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(gripper_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(arm_asset.IsValid());
    ASSERT_TRUE(gripper_asset.IsValid());

    // Author World: switch Arm to Assembly briefly to attach local children at exact assembly poses,
    // then return Arm to its inherited Motion state (no overrides on Arm at all!).
    {
        auto* world = Object::New<Node3D>();
        world->SetName("World");
        auto* arm_inst = Object::PointerCastTo<Robot3D>(arm_asset->Instantiate());
        ASSERT_NE(arm_inst, nullptr);
        arm_inst->SetSceneInstance(arm_asset);
        world->AddChild(arm_inst);
        ASSERT_EQ(arm_inst->GetMode(), RobotMode::Motion);

        // Temporarily switch to Assembly to place local attachments cleanly in assembly coordinates.
        arm_inst->SetMode(RobotMode::Assembly);

        Node* arm_joint = arm_inst->GetNodeOrNull(NodePath("ArmJoint"));
        Node* wrist_link = arm_inst->GetNodeOrNull(NodePath("ArmJoint/WristLink"));
        ASSERT_NE(arm_joint, nullptr);
        ASSERT_NE(wrist_link, nullptr);

        // Direct local child under Joint3D (tests Joint3D::AddChildNotify double-offset regression!).
        auto* joint_cam = Object::New<Camera3D>();
        joint_cam->SetName("JointMountCam");
        joint_cam->SetPosition(Vector3(0.5, 0.0, 0.25));
        arm_joint->AddChild(joint_cam);

        // Local child under driven Link3D.
        auto* wrist_cam = Object::New<Camera3D>();
        wrist_cam->SetName("WristCam");
        wrist_cam->SetPosition(Vector3(0.0, 0.0, 0.3));
        wrist_link->AddChild(wrist_cam);

        // Local nested Motion-mode Robot3D gripper under WristLink.
        auto* gripper_inst = Object::PointerCastTo<Robot3D>(gripper_asset->Instantiate());
        ASSERT_NE(gripper_inst, nullptr);
        gripper_inst->SetSceneInstance(gripper_asset);
        ASSERT_TRUE(gripper_inst->SetPropertyOverride(
                NodePath("."), "position", Variant(Vector3(0.25, 0.0, 0.0))));
        wrist_link->AddChild(gripper_inst);

        arm_inst->SetMode(RobotMode::Motion);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(world, PackedScene::PackMode::Authoring));
        ASSERT_TRUE(ResourceSaver::Save(packed, world_path));
        Object::Delete(world);
    }

    // Reload World from disk and verify ZERO double motion offset.
    auto reloaded_world = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(reloaded_world.IsValid());
    Node* world_root = reloaded_world->Instantiate();
    ASSERT_NE(world_root, nullptr);

    auto* arm = Object::PointerCastTo<Robot3D>(world_root->GetNodeOrNull(NodePath("Arm")));
    auto* wrist_link = Object::PointerCastTo<Link3D>(world_root->GetNodeOrNull(NodePath("Arm/ArmJoint/WristLink")));
    auto* joint_cam = Object::PointerCastTo<Camera3D>(world_root->GetNodeOrNull(NodePath("Arm/ArmJoint/JointMountCam")));
    auto* wrist_cam = Object::PointerCastTo<Camera3D>(world_root->GetNodeOrNull(NodePath("Arm/ArmJoint/WristLink/WristCam")));
    auto* gripper = Object::PointerCastTo<Robot3D>(world_root->GetNodeOrNull(NodePath("Arm/ArmJoint/WristLink/Gripper")));
    auto* finger = Object::PointerCastTo<Link3D>(
            world_root->GetNodeOrNull(NodePath("Arm/ArmJoint/WristLink/Gripper/FingerJoint/FingerLink")));
    ASSERT_NE(arm, nullptr);
    ASSERT_NE(wrist_link, nullptr);
    ASSERT_NE(joint_cam, nullptr);
    ASSERT_NE(wrist_cam, nullptr);
    ASSERT_NE(gripper, nullptr);
    ASSERT_NE(finger, nullptr);

    EXPECT_EQ(arm->GetMode(), RobotMode::Motion);
    EXPECT_EQ(gripper->GetMode(), RobotMode::Motion);

    // Motion pose: ArmJoint displaced +0.4 along +X (applied ONCE, never +0.8!).
    EXPECT_TRUE(wrist_link->GetPosition().isApprox(Vector3(1.4, 0.0, 0.0), 1.0e-5))
            << "wrist_link pos=" << wrist_link->GetPosition().transpose();
    EXPECT_TRUE(joint_cam->GetPosition().isApprox(Vector3(0.9, 0.0, 0.25), 1.0e-5))
            << "joint_cam pos=" << joint_cam->GetPosition().transpose();
    EXPECT_TRUE(wrist_cam->GetPosition().isApprox(Vector3(0.0, 0.0, 0.3), 1.0e-5));
    EXPECT_TRUE(gripper->GetPosition().isApprox(Vector3(0.25, 0.0, 0.0), 1.0e-5));
    // Gripper's own FingerJoint displaced +0.2 along +Y (0.5 + 0.2 = 0.7, applied ONCE!).
    EXPECT_TRUE(finger->GetPosition().isApprox(Vector3(0.0, 0.7, 0.0), 1.0e-5))
            << "finger pos=" << finger->GetPosition().transpose();

    // Switching outer Arm back to Assembly restores exact assembly poses of Arm's direct
    // children WITHOUT disturbing independent Gripper's Motion mode or finger pose!
    arm->SetMode(RobotMode::Assembly);
    EXPECT_TRUE(wrist_link->GetPosition().isApprox(Vector3(1.0, 0.0, 0.0), 1.0e-5));
    EXPECT_TRUE(joint_cam->GetPosition().isApprox(Vector3(0.5, 0.0, 0.25), 1.0e-5))
            << "assembly joint_cam pos=" << joint_cam->GetPosition().transpose();
    EXPECT_EQ(gripper->GetMode(), RobotMode::Motion);
    EXPECT_TRUE(finger->GetPosition().isApprox(Vector3(0.0, 0.7, 0.0), 1.0e-5));

    // Also verify Motion mode + joint_position override on Arm (0.7) with local attachments.
    arm->SetMode(RobotMode::Motion);
    ASSERT_TRUE(arm->SetPropertyOverride(
            NodePath("ArmJoint"), "joint_position", Variant(static_cast<RealType>(0.7))));
    EXPECT_TRUE(joint_cam->GetPosition().isApprox(Vector3(1.2, 0.0, 0.25), 1.0e-5));

    const std::string world_override_path = "res://p21a3_motion_world_override.jscn";
    {
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(world_root, PackedScene::PackMode::Authoring));
        ASSERT_TRUE(ResourceSaver::Save(packed, world_override_path));
    }
    Object::Delete(world_root);

    auto reloaded_override = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_override_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(reloaded_override.IsValid());
    Node* world_root_2 = reloaded_override->Instantiate();
    ASSERT_NE(world_root_2, nullptr);
    auto* arm_2 = Object::PointerCastTo<Robot3D>(world_root_2->GetNodeOrNull(NodePath("Arm")));
    auto* joint_cam_2 = Object::PointerCastTo<Camera3D>(world_root_2->GetNodeOrNull(NodePath("Arm/ArmJoint/JointMountCam")));
    ASSERT_NE(arm_2, nullptr);
    ASSERT_NE(joint_cam_2, nullptr);
    EXPECT_TRUE(joint_cam_2->GetPosition().isApprox(Vector3(1.2, 0.0, 0.25), 1.0e-5));
    arm_2->SetMode(RobotMode::Assembly);
    EXPECT_TRUE(joint_cam_2->GetPosition().isApprox(Vector3(0.5, 0.0, 0.25), 1.0e-5));
    Object::Delete(world_root_2);
}

TEST_F(TestResourceFormatScene, p21a4_outer_instance_bind_unbind_reversibility_preserves_inner_locals_and_unresolved_attachments) {
    using namespace gobot;

    const std::string robot_path = "res://p21a4_rev_robot.jscn";
    const std::string gripper_path = "res://p21a4_rev_gripper.jscn";
    const std::string world_path = "res://p21a4_rev_world.jscn";
    const std::string unbound_world_path = "res://p21a4_rev_world_unbound.jscn";

    {
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        auto* wrist = Object::New<Node3D>();
        wrist->SetName("Wrist");
        robot->AddChild(wrist);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
        Object::Delete(robot);
    }
    {
        auto* gripper = Object::New<Node3D>();
        gripper->SetName("Gripper");
        auto* finger = Object::New<Node3D>();
        finger->SetName("Finger");
        gripper->AddChild(finger);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(gripper));
        ASSERT_TRUE(ResourceSaver::Save(packed, gripper_path));
        Object::Delete(gripper);
    }

    // Write v5 World with Robot[inst] -> Wrist -> local Camera, local nested Gripper[inst],
    // AND an unresolved local attachment Tip under missing path "Gone".
    Json world_doc = {
            {"__VERSION__", kSceneDocumentCurrentVersion},
            {"__META_TYPE__", "SCENE"},
            {"__TYPE__", "PackedScene"},
            {"__EXT_RESOURCES__", Json::array({
                    {{"__ID__", "1_robot"}, {"__PATH__", robot_path}, {"__TYPE__", "PackedScene"}},
                    {{"__ID__", "2_gripper"}, {"__PATH__", gripper_path}, {"__TYPE__", "PackedScene"}}
            })},
            {"__SUB_RESOURCES__", Json::array()},
            {"__NODES__", Json::array({
                    {{"type", "Node3D"}, {"name", "World"}, {"parent", -1}, {"properties", Json::object()}},
                    {{"type", "Node3D"}, {"name", "Robot"}, {"parent", 0}, {"instance", "ExtResource(1_robot)"}},
                    {{"type", "Node3D"}, {"name", "Camera"}, {"parent", 1}, {"parent_subpath", "Wrist"},
                     {"properties", {{"semantic_label", "local_cam"}}}},
                    {{"type", "Node3D"}, {"name", "Gripper"}, {"parent", 1}, {"parent_subpath", "Wrist"},
                     {"instance", "ExtResource(2_gripper)"}},
                    {{"type", "Node3D"}, {"name", "Tip"}, {"parent", 1}, {"parent_subpath", "Gone"},
                     {"properties", {{"semantic_label", "unresolved_tip"}}}}
            })}
    };
    {
        std::ofstream out(project_settings.GlobalizePath(world_path), std::ios::binary | std::ios::trunc);
        out << world_doc.dump(4);
    }

    auto world_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(world_scene.IsValid());

    Node* root = world_scene->Instantiate();
    ASSERT_NE(root, nullptr);

    Node* robot = root->GetNodeOrNull(NodePath("Robot"));
    Node* wrist = root->GetNodeOrNull(NodePath("Robot/Wrist"));
    Node* camera = root->GetNodeOrNull(NodePath("Robot/Wrist/Camera"));
    Node* gripper = root->GetNodeOrNull(NodePath("Robot/Wrist/Gripper"));
    Node* finger = root->GetNodeOrNull(NodePath("Robot/Wrist/Gripper/Finger"));
    ASSERT_NE(robot, nullptr);
    ASSERT_NE(wrist, nullptr);
    ASSERT_NE(camera, nullptr);
    ASSERT_NE(gripper, nullptr);
    ASSERT_NE(finger, nullptr);
    ASSERT_FALSE(camera->IsInheritedFromSceneInstance());
    ASSERT_EQ(Node::FindOwningSceneInstance(camera), nullptr);
    ASSERT_EQ(Node::FindOwningSceneInstance(finger), gripper);
    ASSERT_EQ(robot->GetUnresolvedInstanceAttachments().size(), 1u);

    // Bind outer World as a scene instance, then add an outer-local node while bound.
    root->SetSceneInstance(world_scene);
    EXPECT_TRUE(robot->IsInheritedFromSceneInstance());
    EXPECT_TRUE(wrist->IsInheritedFromSceneInstance());
    EXPECT_TRUE(camera->IsInheritedFromSceneInstance());
    EXPECT_TRUE(gripper->IsInheritedFromSceneInstance());
    EXPECT_TRUE(finger->IsInheritedFromSceneInstance());
    EXPECT_EQ(Node::FindOwningSceneInstance(camera), root);
    EXPECT_EQ(Node::FindOwningSceneInstance(finger), root);

    auto* outer_local = Object::New<Node3D>();
    outer_local->SetName("OuterLocal");
    wrist->AddChild(outer_local);
    EXPECT_FALSE(outer_local->IsInheritedFromSceneInstance());
    EXPECT_EQ(Node::FindOwningSceneInstance(outer_local), nullptr);

    // Unbind outer World -> every inner layer's ownership AND unresolved attachment MUST be restored!
    root->SetSceneInstance({});
    EXPECT_FALSE(robot->IsInheritedFromSceneInstance());
    EXPECT_EQ(Node::FindOwningSceneInstance(robot), robot);
    EXPECT_TRUE(wrist->IsInheritedFromSceneInstance());
    EXPECT_EQ(Node::FindOwningSceneInstance(wrist), robot);
    EXPECT_FALSE(camera->IsInheritedFromSceneInstance());
    EXPECT_EQ(Node::FindOwningSceneInstance(camera), nullptr);
    EXPECT_FALSE(gripper->IsInheritedFromSceneInstance());
    EXPECT_EQ(Node::FindOwningSceneInstance(gripper), gripper);
    EXPECT_TRUE(finger->IsInheritedFromSceneInstance());
    EXPECT_EQ(Node::FindOwningSceneInstance(finger), gripper);
    EXPECT_FALSE(outer_local->IsInheritedFromSceneInstance());
    EXPECT_EQ(Node::FindOwningSceneInstance(outer_local), nullptr);
    EXPECT_EQ(robot->GetUnresolvedInstanceAttachments().size(), 1u);

    // Pack and save unbound scene -> must remain v5 with all local nodes AND unresolved Tip preserved!
    {
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(root, PackedScene::PackMode::Authoring));
        EXPECT_EQ(packed->GetState()->GetNodeCount(), 6u); // World, Robot, Camera, Gripper, OuterLocal, Tip
        ASSERT_TRUE(ResourceSaver::Save(packed, unbound_world_path));
    }
    Object::Delete(root);

    const Json saved_json = LoadJsonFile(project_settings.GlobalizePath(unbound_world_path));
    EXPECT_EQ(saved_json["__VERSION__"], kSceneDocumentCurrentVersion);
    ASSERT_EQ(saved_json["__NODES__"].size(), 6u);

    auto reloaded_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(unbound_world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(reloaded_scene.IsValid());
    Node* restored = reloaded_scene->Instantiate();
    ASSERT_NE(restored, nullptr);
    EXPECT_NE(restored->GetNodeOrNull(NodePath("Robot/Wrist/Camera")), nullptr);
    EXPECT_NE(restored->GetNodeOrNull(NodePath("Robot/Wrist/Gripper/Finger")), nullptr);
    EXPECT_NE(restored->GetNodeOrNull(NodePath("Robot/Wrist/OuterLocal")), nullptr);
    ASSERT_NE(restored->GetNodeOrNull(NodePath("Robot")), nullptr);
    EXPECT_EQ(restored->GetNodeOrNull(NodePath("Robot"))->GetUnresolvedInstanceAttachments().size(), 1u);
    Object::Delete(restored);
}

TEST_F(TestResourceFormatScene, p21a4_inherited_cache_and_instantiation_share_canonical_name_normalization_and_preserve_generated_names) {
    using namespace gobot;

    const std::string robot_path = "res://p21a4_name_robot.jscn";
    const std::string conflict_world_path = "res://p21a4_name_conflict.jscn";

    {
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        auto* wrist = Object::New<Node3D>();
        wrist->SetName("Wrist");
        robot->AddChild(wrist);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
        Object::Delete(robot);
    }

    // 1. "Cam era" ("first") followed by "Camera" ("second") under Robot/Wrist.
    // Both normalize to "Camera": live tree AND inherited cache MUST pick "first" and preserve "second" as NameConflict.
    Json conflict_doc = {
            {"__VERSION__", kSceneDocumentCurrentVersion},
            {"__META_TYPE__", "SCENE"},
            {"__TYPE__", "PackedScene"},
            {"__EXT_RESOURCES__", Json::array({
                    {{"__ID__", "1_robot"}, {"__PATH__", robot_path}, {"__TYPE__", "PackedScene"}}
            })},
            {"__SUB_RESOURCES__", Json::array()},
            {"__NODES__", Json::array({
                    {{"type", "Node3D"}, {"name", "World"}, {"parent", -1}, {"properties", Json::object()}},
                    {{"type", "Node3D"}, {"name", "Robot"}, {"parent", 0}, {"instance", "ExtResource(1_robot)"}},
                    {{"type", "Node3D"}, {"name", "Cam era"}, {"parent", 1}, {"parent_subpath", "Wrist"},
                     {"properties", {{"semantic_label", "first"}}}},
                    {{"type", "Node3D"}, {"name", "Camera"}, {"parent", 1}, {"parent_subpath", "Wrist"},
                     {"properties", {{"semantic_label", "second"}}}}
            })}
    };
    {
        std::ofstream out(project_settings.GlobalizePath(conflict_world_path), std::ios::binary | std::ios::trunc);
        out << conflict_doc.dump(4);
    }

    auto conflict_world = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(conflict_world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(conflict_world.IsValid());

    Node* root = conflict_world->Instantiate();
    ASSERT_NE(root, nullptr);
    const NodePath cam_path("Robot/Wrist/Camera");
    Node* camera = root->GetNodeOrNull(cam_path);
    ASSERT_NE(camera, nullptr);
    EXPECT_EQ(camera->GetSemanticLabel(), "first");
    EXPECT_EQ(root->GetNodeOrNull(NodePath("Robot"))->GetUnresolvedInstanceAttachments().size(), 1u);
    EXPECT_FALSE(conflict_world->HasNodePath(NodePath("Robot/Wrist/Cam era")));
    EXPECT_TRUE(conflict_world->HasNodePath(cam_path));
    EXPECT_EQ(conflict_world->GetInheritedProperty(cam_path, "semantic_label").convert<std::string>(), "first");

    // 2. Auto-generated sibling name "@Camera@1" must survive BOTH Authoring and ExpandInstances!
    Node* wrist = root->GetNodeOrNull(NodePath("Robot/Wrist"));
    ASSERT_NE(wrist, nullptr);
    auto* dup_cam = Object::New<Node3D>();
    dup_cam->SetName("Camera");
    wrist->AddChild(dup_cam);
    ASSERT_EQ(dup_cam->GetName(), "@Camera@1");

    const NodePath gen_path("Robot/Wrist/@Camera@1");
    ASSERT_EQ(root->GetNodeOrNull(gen_path), dup_cam);

    for (auto mode : {PackedScene::PackMode::Authoring, PackedScene::PackMode::ExpandInstances}) {
        auto copy = MakeRef<PackedScene>();
        ASSERT_TRUE(copy->Pack(root, mode));
        EXPECT_TRUE(copy->HasNodePath(gen_path)) << "mode=" << static_cast<int>(mode);
        Node* clone = copy->Instantiate();
        ASSERT_NE(clone, nullptr);
        EXPECT_NE(clone->GetNodeOrNull(gen_path), nullptr) << "mode=" << static_cast<int>(mode);
        Object::Delete(clone);
    }
    Object::Delete(root);
}

TEST_F(TestResourceFormatScene, p21a4_raii_bulk_restore_on_deferred_failure_parented_callback_timing_and_legacy_unnamed_migration) {
    using namespace gobot;

    // 1. Bulk property restore MUST stay strictly 1:1 paired even when a deferred property fails.
    {
        auto host_scene = MakeRef<PackedScene>();
        host_scene->GetState()->AddNode(SceneState::NodeData{
                .type = "P21LifecycleProbeNode",
                .name = "Host"});

        auto failing_scene = MakeRef<PackedScene>();
        failing_scene->GetState()->AddNode(SceneState::NodeData{
                .type = "Robot3D",
                .name = "World",
                .parent = -1,
                .properties = {{"mode", Variant(Vector3(1.0, 2.0, 3.0))}}});
        failing_scene->GetState()->AddNode(SceneState::NodeData{
                .type = "P21LifecycleProbeNode",
                .name = "Host",
                .parent = 0,
                .instance = host_scene});
        failing_scene->GetState()->AddNode(SceneState::NodeData{
                .type = "Node3D",
                .name = "Camera",
                .parent = 1,
                .parent_subpath = NodePath(".")});

        P21LifecycleProbeNode::s_before_bulk_count = 0;
        P21LifecycleProbeNode::s_after_bulk_count = 0;
        Node* failed_root = failing_scene->Instantiate();
        EXPECT_EQ(failed_root, nullptr);
        EXPECT_EQ(P21LifecycleProbeNode::s_before_bulk_count, 1);
        EXPECT_EQ(P21LifecycleProbeNode::s_after_bulk_count, 1);
    }

    // 2. Local child OnSceneInstantiated() MUST observe its real mounted parent in both Authoring and ExpandInstances.
    {
        auto robot_scene = MakeRef<PackedScene>();
        robot_scene->GetState()->AddNode(SceneState::NodeData{.type = "Node3D", .name = "Robot", .parent = -1});
        robot_scene->GetState()->AddNode(SceneState::NodeData{.type = "Node3D", .name = "Wrist", .parent = 0});

        auto world_scene = MakeRef<PackedScene>();
        world_scene->GetState()->AddNode(SceneState::NodeData{.type = "Node3D", .name = "World", .parent = -1});
        world_scene->GetState()->AddNode(SceneState::NodeData{
                .type = "Node3D", .name = "Robot", .parent = 0, .instance = robot_scene});
        world_scene->GetState()->AddNode(SceneState::NodeData{
                .type = "P21LifecycleProbeNode",
                .name = "Sensor",
                .parent = 1,
                .parent_subpath = NodePath("Wrist")});

        P21LifecycleProbeNode::s_last_saw_parent_on_instantiated = false;
        P21LifecycleProbeNode::s_last_parent_name_on_instantiated.clear();
        Node* world_root = world_scene->Instantiate();
        ASSERT_NE(world_root, nullptr);
        EXPECT_TRUE(P21LifecycleProbeNode::s_last_saw_parent_on_instantiated);
        EXPECT_EQ(P21LifecycleProbeNode::s_last_parent_name_on_instantiated, "Wrist");

        auto expanded = MakeRef<PackedScene>();
        ASSERT_TRUE(expanded->Pack(world_root, PackedScene::PackMode::ExpandInstances));
        P21LifecycleProbeNode::s_last_saw_parent_on_instantiated = false;
        P21LifecycleProbeNode::s_last_parent_name_on_instantiated.clear();
        Node* clone = expanded->Instantiate();
        ASSERT_NE(clone, nullptr);
        EXPECT_TRUE(P21LifecycleProbeNode::s_last_saw_parent_on_instantiated);
        EXPECT_EQ(P21LifecycleProbeNode::s_last_parent_name_on_instantiated, "Wrist");
        Object::Delete(clone);
        Object::Delete(world_root);
    }

    // 3. Canonical v1 document with synthesized generated name under parent_subpath "." loads cleanly
    //    without NameConflict, while unmigrated legacy v4 documents are rejected.
    {
        const std::string robot_path = "res://p21a4_legacy_robot.jscn";
        const std::string v1_named_path = "res://p21a4_v1_generated_name.jscn";
        const std::string legacy_v4_path = "res://p21a4_legacy_unnamed_v4.jscn";
        {
            auto* robot = Object::New<Node3D>();
            robot->SetName("Robot");
            auto* wrist = Object::New<Node3D>();
            wrist->SetName("Wrist");
            robot->AddChild(wrist);
            auto packed = MakeRef<PackedScene>();
            ASSERT_TRUE(packed->Pack(robot));
            ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
            Object::Delete(robot);
        }

        Json v4_doc = {
                {"__VERSION__", 4},
                {"__META_TYPE__", "SCENE"},
                {"__TYPE__", "PackedScene"},
                {"__EXT_RESOURCES__", Json::array({
                        {{"__ID__", "1_robot"}, {"__PATH__", robot_path}, {"__TYPE__", "PackedScene"}}
                })},
                {"__SUB_RESOURCES__", Json::array()},
                {"__NODES__", Json::array({
                        {{"type", "Node3D"}, {"name", "World"}, {"parent", -1}},
                        {{"type", "Node3D"}, {"name", "Robot"}, {"parent", 0}, {"instance", "ExtResource(1_robot)"}},
                        {{"type", "Node3D"}, {"parent", 1}, {"properties", {{"semantic_label", "legacy"}}}}
                })}
        };
        {
            std::ofstream out(project_settings.GlobalizePath(legacy_v4_path), std::ios::binary | std::ios::trunc);
            out << v4_doc.dump(4);
        }
        EXPECT_FALSE(ResourceLoader::Load(
                legacy_v4_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace).IsValid());

        Json v1_doc = {
                {"__VERSION__", kSceneDocumentCurrentVersion},
                {"__META_TYPE__", "SCENE"},
                {"__TYPE__", "PackedScene"},
                {"__EXT_RESOURCES__", Json::array({
                        {{"__ID__", "1_robot"}, {"__PATH__", robot_path}, {"__TYPE__", "PackedScene"}}
                })},
                {"__SUB_RESOURCES__", Json::array()},
                {"__NODES__", Json::array({
                        {{"type", "Node3D"}, {"name", "World"}, {"parent", -1}},
                        {{"type", "Node3D"}, {"name", "Robot"}, {"parent", 0}, {"instance", "ExtResource(1_robot)"}},
                        {{"type", "Node3D"}, {"name", "@Node3D@legacy_2"}, {"parent", 1}, {"parent_subpath", "."},
                         {"properties", {{"semantic_label", "legacy"}}}}
                })}
        };
        {
            std::ofstream out(project_settings.GlobalizePath(v1_named_path), std::ios::binary | std::ios::trunc);
            out << v1_doc.dump(4);
        }

        auto loaded = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(v1_named_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
        ASSERT_TRUE(loaded.IsValid());
        Node* root = loaded->Instantiate();
        ASSERT_NE(root, nullptr);
        Node* robot = root->GetNodeOrNull(NodePath("Robot"));
        ASSERT_NE(robot, nullptr);
        EXPECT_EQ(robot->GetChildCount(), 2u);
        EXPECT_TRUE(robot->GetUnresolvedInstanceAttachments().empty());
        Node* migrated_child = robot->GetChild(1);
        ASSERT_NE(migrated_child, nullptr);
        EXPECT_EQ(migrated_child->GetName(), "@Node3D@legacy_2");
        EXPECT_EQ(migrated_child->GetSemanticLabel(), "legacy");
        EXPECT_TRUE(loaded->HasNodePath(NodePath("Robot/" + migrated_child->GetName())));
        Object::Delete(root);
    }
}

TEST_F(TestResourceFormatScene, p21b0_local_nested_instance_callbacks_wait_for_mount_and_deferred_api_is_silent) {
    using namespace gobot;

    auto robot_scene = MakeRef<PackedScene>();
    robot_scene->GetState()->AddNode(SceneState::NodeData{.type = "Node3D", .name = "Robot", .parent = -1});
    robot_scene->GetState()->AddNode(SceneState::NodeData{.type = "Node3D", .name = "Wrist", .parent = 0});

    auto gripper_scene = MakeRef<PackedScene>();
    gripper_scene->GetState()->AddNode(SceneState::NodeData{
            .type = "P21LifecycleProbeNode", .name = "Gripper", .parent = -1});
    gripper_scene->GetState()->AddNode(SceneState::NodeData{
            .type = "P21LifecycleProbeNode", .name = "Finger", .parent = 0});

    auto world_scene = MakeRef<PackedScene>();
    world_scene->GetState()->AddNode(SceneState::NodeData{.type = "Node3D", .name = "World", .parent = -1});
    world_scene->GetState()->AddNode(SceneState::NodeData{
            .type = "Node3D", .name = "Robot", .parent = 0, .instance = robot_scene});
    world_scene->GetState()->AddNode(SceneState::NodeData{
            .type = "P21LifecycleProbeNode",
            .name = "LocalGripper",
            .parent = 1,
            .parent_subpath = NodePath("Wrist"),
            .instance = gripper_scene});

    // 1. Instantiate() fires OnSceneInstantiated() on both local nested instance root and its
    //    inherited child AFTER LocalGripper is mounted under Robot/Wrist.
    P21LifecycleProbeNode::s_on_instantiated_count = 0;
    P21LifecycleProbeNode::s_instantiated_parent_log.clear();
    Node* world_root = world_scene->Instantiate();
    ASSERT_NE(world_root, nullptr);
    auto* local_gripper = Object::PointerCastTo<P21LifecycleProbeNode>(
            world_root->GetNodeOrNull(NodePath("Robot/Wrist/LocalGripper")));
    auto* finger = Object::PointerCastTo<P21LifecycleProbeNode>(
            world_root->GetNodeOrNull(NodePath("Robot/Wrist/LocalGripper/Finger")));
    ASSERT_NE(local_gripper, nullptr);
    ASSERT_NE(finger, nullptr);
    EXPECT_EQ(P21LifecycleProbeNode::s_on_instantiated_count, 2);
    EXPECT_EQ(local_gripper->on_instantiated_count, 1);
    EXPECT_EQ(finger->on_instantiated_count, 1);
    ASSERT_EQ(P21LifecycleProbeNode::s_instantiated_parent_log.size(), 2u);
    EXPECT_EQ(P21LifecycleProbeNode::s_instantiated_parent_log[0],
              std::make_pair(std::string("LocalGripper"), std::string("Wrist")));
    EXPECT_EQ(P21LifecycleProbeNode::s_instantiated_parent_log[1],
              std::make_pair(std::string("Finger"), std::string("LocalGripper")));
    Object::Delete(world_root);

    // 2. InstantiateDeferred() emits ZERO callbacks until DispatchSceneInstantiated() is invoked.
    P21LifecycleProbeNode::s_on_instantiated_count = 0;
    P21LifecycleProbeNode::s_instantiated_parent_log.clear();
    std::vector<Node*> pending;
    Node* deferred_root = world_scene->InstantiateDeferred(&pending);
    ASSERT_NE(deferred_root, nullptr);
    EXPECT_EQ(P21LifecycleProbeNode::s_on_instantiated_count, 0);
    EXPECT_FALSE(pending.empty());
    Object::Delete(deferred_root);
    EXPECT_EQ(P21LifecycleProbeNode::s_on_instantiated_count, 0);
}

TEST_F(TestResourceFormatScene, p21b0_ordinary_sibling_normalized_name_collision_matches_inherited_cache) {
    using namespace gobot;

    auto asset_scene = MakeRef<PackedScene>();
    asset_scene->GetState()->AddNode(SceneState::NodeData{
            .type = "Node3D", .name = "AssetRoot", .parent = -1});
    asset_scene->GetState()->AddNode(SceneState::NodeData{
            .type = "Node3D",
            .name = "Cam era",
            .parent = 0,
            .properties = {{"semantic_label", Variant(std::string("first"))}}});
    asset_scene->GetState()->AddNode(SceneState::NodeData{
            .type = "Node3D",
            .name = "Camera",
            .parent = 0,
            .properties = {{"semantic_label", Variant(std::string("second"))}}});

    Node* instance_root = asset_scene->Instantiate();
    ASSERT_NE(instance_root, nullptr);
    instance_root->SetSceneInstance(asset_scene);

    ASSERT_EQ(instance_root->GetChildCount(), 2u);
    Node* first_cam = instance_root->GetChild(0);
    Node* second_cam = instance_root->GetChild(1);
    ASSERT_NE(first_cam, nullptr);
    ASSERT_NE(second_cam, nullptr);
    EXPECT_EQ(first_cam->GetName(), "Camera");
    EXPECT_EQ(second_cam->GetName(), "@Camera@1");
    EXPECT_EQ(first_cam->GetSemanticLabel(), "first");
    EXPECT_EQ(second_cam->GetSemanticLabel(), "second");

    // InheritedPropertyCache MUST resolve the exact same values as the runtime tree so Revert works.
    Variant inherited_first;
    Variant inherited_second;
    ASSERT_TRUE(asset_scene->TryGetInheritedProperty(NodePath("Camera"), "semantic_label", &inherited_first));
    ASSERT_TRUE(asset_scene->TryGetInheritedProperty(NodePath("@Camera@1"), "semantic_label", &inherited_second));
    EXPECT_EQ(inherited_first.get_value<std::string>(), "first");
    EXPECT_EQ(inherited_second.get_value<std::string>(), "second");

    // Overriding Camera and clearing (Revert) restores "first", never "second".
    ASSERT_TRUE(instance_root->SetPropertyOverride(
            NodePath("Camera"), "semantic_label", Variant(std::string("overridden"))));
    EXPECT_EQ(first_cam->GetSemanticLabel(), "overridden");
    ASSERT_TRUE(instance_root->ClearPropertyOverride(NodePath("Camera"), "semantic_label"));
    EXPECT_EQ(first_cam->GetSemanticLabel(), "first");

    Object::Delete(instance_root);
}

TEST_F(TestResourceFormatScene, p21b0_v1_colliding_local_attachments_preserve_name_conflict_and_reject_legacy_v4) {
    using namespace gobot;

    const std::string robot_path = "res://p21b0_legacy_robot.jscn";
    const std::string legacy_v4_path = "res://p21b0_legacy_dup_v4.jscn";
    const std::string strict_v1_path = "res://p21b0_strict_dup_v1.jscn";
    {
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        auto* wrist = Object::New<Node3D>();
        wrist->SetName("Wrist");
        wrist->SetSemanticLabel("inherited_wrist");
        robot->AddChild(wrist);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
        Object::Delete(robot);
    }

    // Legacy v4 document is rejected by the v1 loader.
    Json v4_doc = {
            {"__VERSION__", 4},
            {"__META_TYPE__", "SCENE"},
            {"__TYPE__", "PackedScene"},
            {"__EXT_RESOURCES__", Json::array({
                    {{"__ID__", "1_robot"}, {"__PATH__", robot_path}, {"__TYPE__", "PackedScene"}}
            })},
            {"__SUB_RESOURCES__", Json::array()},
            {"__NODES__", Json::array({
                    {{"type", "Node3D"}, {"name", "World"}, {"parent", -1}},
                    {{"type", "Node3D"}, {"name", "Robot"}, {"parent", 0}, {"instance", "ExtResource(1_robot)"}},
                    {{"type", "Node3D"}, {"name", "Wrist"}, {"parent", 1}, {"properties", {{"semantic_label", "legacy_wrist_collision"}}}}
            })}
    };
    {
        std::ofstream out(project_settings.GlobalizePath(legacy_v4_path), std::ios::binary | std::ios::trunc);
        out << v4_doc.dump(4);
    }
    EXPECT_FALSE(ResourceLoader::Load(
            legacy_v4_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace).IsValid());

    // Canonical v1 document strictly preserves NameConflict as UnresolvedInstanceAttachment.
    Json v1_doc = {
            {"__VERSION__", kSceneDocumentCurrentVersion},
            {"__META_TYPE__", "SCENE"},
            {"__TYPE__", "PackedScene"},
            {"__EXT_RESOURCES__", Json::array({
                    {{"__ID__", "1_robot"}, {"__PATH__", robot_path}, {"__TYPE__", "PackedScene"}}
            })},
            {"__SUB_RESOURCES__", Json::array()},
            {"__NODES__", Json::array({
                    {{"type", "Node3D"}, {"name", "World"}, {"parent", -1}},
                    {{"type", "Node3D"}, {"name", "Robot"}, {"parent", 0}, {"instance", "ExtResource(1_robot)"}},
                    {{"type", "Node3D"}, {"name", "Wrist"}, {"parent", 1}, {"parent_subpath", "."},
                     {"properties", {{"semantic_label", "v1_conflict"}}}}
            })}
    };
    {
        std::ofstream out(project_settings.GlobalizePath(strict_v1_path), std::ios::binary | std::ios::trunc);
        out << v1_doc.dump(4);
    }

    auto loaded_v1 = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(strict_v1_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(loaded_v1.IsValid());
    Node* root_v1 = loaded_v1->Instantiate();
    ASSERT_NE(root_v1, nullptr);
    Node* robot_v1 = root_v1->GetNodeOrNull(NodePath("Robot"));
    ASSERT_NE(robot_v1, nullptr);
    EXPECT_EQ(robot_v1->GetChildCount(), 1u);
    ASSERT_EQ(robot_v1->GetUnresolvedInstanceAttachments().size(), 1u);
    EXPECT_EQ(robot_v1->GetUnresolvedInstanceAttachments()[0].reason, UnresolvedAttachmentReason::NameConflict);
    Object::Delete(root_v1);
}

TEST_F(TestResourceFormatScene, p21b0_cycle_detection_blocks_transitive_cycles_and_preserves_save_as_target) {
    using namespace gobot;

    const std::string scene_a_path = "res://p21b0_cycle_a.jscn";
    const std::string scene_b_path = "res://p21b0_cycle_b.jscn";

    // Create A.jscn (valid leaf scene).
    {
        auto* root_a = Object::New<Node3D>();
        root_a->SetName("SceneA");
        root_a->SetSemanticLabel("original_a");
        auto packed_a = MakeRef<PackedScene>();
        ASSERT_TRUE(packed_a->Pack(root_a));
        ASSERT_TRUE(ResourceSaver::Save(packed_a, scene_a_path));
        Object::Delete(root_a);
    }

    std::string original_a_bytes;
    {
        std::ifstream in(project_settings.GlobalizePath(scene_a_path), std::ios::binary);
        original_a_bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    ASSERT_FALSE(original_a_bytes.empty());

    // Create B.jscn that instances A.jscn.
    auto loaded_a = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(scene_a_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(loaded_a.IsValid());
    {
        auto* root_b = Object::New<Node3D>();
        root_b->SetName("SceneB");
        Node* inst_a = loaded_a->Instantiate();
        ASSERT_NE(inst_a, nullptr);
        inst_a->SetSceneInstance(loaded_a);
        root_b->AddChild(inst_a);
        auto packed_b = MakeRef<PackedScene>();
        ASSERT_TRUE(packed_b->Pack(root_b));
        ASSERT_TRUE(ResourceSaver::Save(packed_b, scene_b_path));
        Object::Delete(root_b);
    }

    auto loaded_b = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(scene_b_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(loaded_b.IsValid());

    // 1. Direct self-cycle A -> A and transitive cycle A -> B -> A are both detected.
    std::string cycle_chain;
    EXPECT_TRUE(PackedScene::WouldCreateSceneDependencyCycle(scene_a_path, loaded_a, &cycle_chain));
    EXPECT_FALSE(cycle_chain.empty());
    EXPECT_TRUE(PackedScene::WouldCreateSceneDependencyCycle(scene_a_path, loaded_b, &cycle_chain));
    EXPECT_NE(cycle_chain.find("p21b0_cycle_b.jscn"), std::string::npos);

    // Non-cyclic target C -> B -> A is allowed.
    EXPECT_FALSE(PackedScene::WouldCreateSceneDependencyCycle("res://p21b0_cycle_c.jscn", loaded_b, &cycle_chain));

    // 2. Saving a scene that instances B.jscn via "Save As -> A.jscn" MUST fail and preserve original A.jscn intact!
    auto* unsaved_world = Object::New<Node3D>();
    unsaved_world->SetName("World");
    Node* inst_b = loaded_b->Instantiate();
    ASSERT_NE(inst_b, nullptr);
    inst_b->SetSceneInstance(loaded_b);
    unsaved_world->AddChild(inst_b);

    auto packed_world = MakeRef<PackedScene>();
    ASSERT_TRUE(packed_world->Pack(unsaved_world));
    EXPECT_TRUE(PackedScene::HasSceneDependencyCycleForSaveTarget(scene_a_path, packed_world, &cycle_chain));
    EXPECT_FALSE(ResourceSaver::Save(packed_world, scene_a_path));

    // Verify A.jscn on disk is byte-for-byte unchanged and still cold-loads cleanly.
    std::string after_a_bytes;
    {
        std::ifstream in(project_settings.GlobalizePath(scene_a_path), std::ios::binary);
        after_a_bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    EXPECT_EQ(after_a_bytes, original_a_bytes);

    auto cold_reloaded_a = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(scene_a_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(cold_reloaded_a.IsValid());
    Node* cold_root = cold_reloaded_a->Instantiate();
    ASSERT_NE(cold_root, nullptr);
    EXPECT_EQ(cold_root->GetSemanticLabel(), "original_a");
    Object::Delete(cold_root);

    // Normal Save of B.jscn over B.jscn (which only references A.jscn) still succeeds.
    EXPECT_FALSE(PackedScene::HasSceneDependencyCycleForSaveTarget(scene_b_path, loaded_b, &cycle_chain));
    EXPECT_TRUE(ResourceSaver::Save(loaded_b, scene_b_path));

    Object::Delete(unsaved_world);
}

TEST_F(TestResourceFormatScene, p21b4_save_cycle_guard_reads_fresh_on_disk_dependencies_across_stale_caches) {
    using namespace gobot;

    const std::string scene_a = "res://p21b4_stale_a.jscn";
    const std::string scene_b = "res://p21b4_stale_b.jscn";
    const std::string scene_c = "res://p21b4_stale_c.jscn";
    auto save_empty_scene = [](const std::string& path, const std::string& root_name) {
        auto* node = Object::New<Node3D>();
        node->SetName(root_name);
        auto packed = MakeRef<PackedScene>();
        EXPECT_TRUE(packed->Pack(node));
        EXPECT_TRUE(ResourceSaver::Save(packed, path));
        Object::Delete(node);
    };
    save_empty_scene(scene_a, "SceneA");
    save_empty_scene(scene_b, "SceneB");
    save_empty_scene(scene_c, "SceneC");

    // Simulate two editors holding stale in-memory PackedScene handles before mutual save:
    // Editor 1 loads B (currently empty) and mounts it under A; Editor 2 loads A (currently empty)
    // and mounts it under B, then saves B.jscn to disk.
    auto stale_b = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(scene_b, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
    auto stale_a = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(scene_a, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(stale_b.IsValid());
    ASSERT_TRUE(stale_a.IsValid());
    stale_b->SetPathWithoutCache(scene_b);
    stale_a->SetPathWithoutCache(scene_a);

    // Save B.jscn -> A.jscn on disk (first edge succeeds).
    {
        auto* root_b = Object::New<Node3D>();
        root_b->SetName("SceneB");
        Node* inst_a = stale_a->Instantiate();
        ASSERT_NE(inst_a, nullptr);
        inst_a->SetSceneInstance(stale_a);
        root_b->AddChild(inst_a);
        auto packed_b = MakeRef<PackedScene>();
        ASSERT_TRUE(packed_b->Pack(root_b));
        ASSERT_TRUE(ResourceSaver::Save(packed_b, scene_b));
        Object::Delete(root_b);
    }

    std::string original_a_bytes;
    {
        std::ifstream in(project_settings.GlobalizePath(scene_a), std::ios::binary);
        original_a_bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    ASSERT_FALSE(original_a_bytes.empty());

    // Now Editor 1 attempts to save A.jscn referencing stale_b (whose in-memory SceneState is STILL
    // empty, while B.jscn on disk now references A.jscn). Saver MUST inspect disk and reject!
    auto* root_a = Object::New<Node3D>();
    root_a->SetName("SceneA");
    Node* inst_b = stale_b->Instantiate();
    ASSERT_NE(inst_b, nullptr);
    inst_b->SetSceneInstance(stale_b);
    root_a->AddChild(inst_b);
    auto packed_a = MakeRef<PackedScene>();
    ASSERT_TRUE(packed_a->Pack(root_a));

    std::string cycle_chain;
    EXPECT_TRUE(PackedScene::WouldCreateSceneDependencyCycle(scene_a, stale_b, &cycle_chain));
    EXPECT_TRUE(PackedScene::HasSceneDependencyCycleForSaveTarget(scene_a, packed_a, &cycle_chain));
    EXPECT_FALSE(ResourceSaver::Save(packed_a, scene_a));

    // Original A.jscn bytes remain intact and both A.jscn and B.jscn cold-load cleanly.
    std::string after_a_bytes;
    {
        std::ifstream in(project_settings.GlobalizePath(scene_a), std::ios::binary);
        after_a_bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    EXPECT_EQ(after_a_bytes, original_a_bytes);
    EXPECT_TRUE(ResourceLoader::Load(scene_a, "PackedScene", ResourceFormatLoader::CacheMode::Ignore).IsValid());
    EXPECT_TRUE(ResourceLoader::Load(scene_b, "PackedScene", ResourceFormatLoader::CacheMode::Ignore).IsValid());

    // Also verify 3-hop transitive stale-cache cycle: B -> C on disk, then C -> A on disk,
    // while packed_a still only holds stale_b (empty in memory).
    {
        auto stale_c = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(scene_c, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(stale_c.IsValid());
        stale_c->SetPathWithoutCache(scene_c);

        // Overwrite B -> C
        auto* root_b2 = Object::New<Node3D>();
        root_b2->SetName("SceneB");
        Node* inst_c = stale_c->Instantiate();
        ASSERT_NE(inst_c, nullptr);
        inst_c->SetSceneInstance(stale_c);
        root_b2->AddChild(inst_c);
        auto packed_b2 = MakeRef<PackedScene>();
        ASSERT_TRUE(packed_b2->Pack(root_b2));
        ASSERT_TRUE(ResourceSaver::Save(packed_b2, scene_b));
        Object::Delete(root_b2);

        // Overwrite C -> A
        auto* root_c = Object::New<Node3D>();
        root_c->SetName("SceneC");
        Node* inst_a2 = stale_a->Instantiate();
        ASSERT_NE(inst_a2, nullptr);
        inst_a2->SetSceneInstance(stale_a);
        root_c->AddChild(inst_a2);
        auto packed_c = MakeRef<PackedScene>();
        ASSERT_TRUE(packed_c->Pack(root_c));
        ASSERT_TRUE(ResourceSaver::Save(packed_c, scene_c));
        Object::Delete(root_c);
    }

    cycle_chain.clear();
    EXPECT_TRUE(PackedScene::HasSceneDependencyCycleForSaveTarget(scene_a, packed_a, &cycle_chain));
    EXPECT_NE(cycle_chain.find("p21b4_stale_c.jscn"), std::string::npos);
    EXPECT_FALSE(ResourceSaver::Save(packed_a, scene_a));

    Object::Delete(root_a);
}

TEST_F(TestResourceFormatScene, p21b4_v1_validation_rejects_malformed_non_string_name_on_instance_child) {
    using namespace gobot;

    const std::string sub_path = "res://p21b4_sub_v1.jscn";
    {
        auto* sub = Object::New<Node3D>();
        sub->SetName("Sub");
        auto p = MakeRef<PackedScene>();
        ASSERT_TRUE(p->Pack(sub));
        ASSERT_TRUE(ResourceSaver::Save(p, sub_path));
        Object::Delete(sub);
    }

    auto make_v1_doc = [&](const Json& child_name_value) {
        return Json{
                {"__VERSION__", kSceneDocumentCurrentVersion},
                {"__META_TYPE__", "SCENE"},
                {"__TYPE__", "PackedScene"},
                {"__EXT_RESOURCES__", Json::array({
                        {{"__ID__", "1_sub"}, {"__PATH__", sub_path}, {"__TYPE__", "PackedScene"}}
                })},
                {"__NODES__", Json::array({
                        {{"type", "Node3D"}, {"name", "World"}, {"parent", -1}},
                        {{"type", "Node3D"}, {"name", "SubInst"}, {"parent", 0}, {"instance", "ExtResource(1_sub)"}},
                        {{"type", "Node3D"}, {"name", child_name_value}, {"parent", 1}, {"parent_subpath", "."}}
                })}
        };
    };

    for (const Json& bad_name : {Json{{"invalid", 1}}, Json(42), Json::array(), Json(true), Json(nullptr)}) {
        const std::string bad_path = "res://p21b4_bad_v1_name.jscn";
        Json doc = make_v1_doc(bad_name);
        {
            std::ofstream out(project_settings.GlobalizePath(bad_path));
            out << doc.dump(2);
        }
        std::string err;
        EXPECT_FALSE(ValidateSceneDocument(doc, bad_path, nullptr, &err))
                << "Expected validation failure for non-string name: " << bad_name.dump();
        EXPECT_FALSE(ResourceLoader::Load(bad_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore).IsValid());
    }
}

TEST_F(TestResourceFormatScene, p21b5_cycle_guard_handles_backslash_external_refs_and_plain_relative_paths) {
    using namespace gobot;

    const std::string scene_a = "res://sub/p21b5_a.jscn";
    const std::string scene_a_deep = "res://deep/nested/p21b5_a2.jscn";
    const std::string scene_b = "res://p21b5_b.jscn";
    const std::string scene_b_sub = "res://dir/p21b5_b2.jscn";

    auto save_empty_node_scene = [](const std::string& path, const std::string& name) {
        auto* root = Object::New<Node3D>();
        root->SetName(name);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(root));
        ASSERT_TRUE(ResourceSaver::Save(packed, path));
        Object::Delete(root);
    };
    save_empty_node_scene(scene_a, "SceneA");
    save_empty_node_scene(scene_a_deep, "SceneA2");

    // Direct self-mount check must reject plain relative / dot-relative / backslash host paths.
    Ref<PackedScene> loaded_a = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(scene_a, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
    ASSERT_TRUE(loaded_a.IsValid());
    for (const std::string& host_alias : {
                 std::string("res://sub/p21b5_a.jscn"),
                 std::string("sub/p21b5_a.jscn"),
                 std::string("./sub/p21b5_a.jscn"),
                 std::string("sub\\p21b5_a.jscn")}) {
        std::string cycle_chain;
        EXPECT_TRUE(PackedScene::WouldCreateSceneDependencyCycle(host_alias, loaded_a, &cycle_chain))
                << "Expected self-cycle detection for host alias: " << host_alias;
    }

    auto write_referencing_scene_with_raw_ext_path =
            [&](const std::string& target_scene_path,
                const std::string& target_root_name,
                const Ref<PackedScene>& dep_scene,
                const std::string& raw_ext_path) {
                auto* root = Object::New<Node3D>();
                root->SetName(target_root_name);
                Node* inst = dep_scene->Instantiate();
                ASSERT_NE(inst, nullptr);
                inst->SetSceneInstance(dep_scene);
                root->AddChild(inst);
                auto packed = MakeRef<PackedScene>();
                ASSERT_TRUE(packed->Pack(root));
                ASSERT_TRUE(ResourceSaver::Save(packed, target_scene_path));
                Object::Delete(root);

                const std::string disk_path = project_settings.GlobalizePath(target_scene_path);
                Json doc = LoadJsonFile(disk_path);
                ASSERT_TRUE(doc.contains("__EXT_RESOURCES__"));
                ASSERT_EQ(doc["__EXT_RESOURCES__"].size(), 1u);
                doc["__EXT_RESOURCES__"][0]["__PATH__"] = raw_ext_path;
                {
                    std::ofstream out(disk_path);
                    out << doc.dump(2);
                }
                // Confirm Gobot's loader actually accepts this exact raw __PATH__.
                Ref<PackedScene> reloaded = dynamic_pointer_cast<PackedScene>(
                        ResourceLoader::Load(target_scene_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
                ASSERT_TRUE(reloaded.IsValid()) << "Loader failed to load " << target_scene_path
                                                << " with raw ext path " << raw_ext_path;
            };

    // 1) Single-backslash relative reference: B -> sub\p21b5_a.jscn
    write_referencing_scene_with_raw_ext_path(scene_b, "SceneB", loaded_a, "sub\\p21b5_a.jscn");
    Ref<PackedScene> loaded_b = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(scene_b, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
    ASSERT_TRUE(loaded_b.IsValid());

    std::string cycle_chain;
    EXPECT_TRUE(PackedScene::WouldCreateSceneDependencyCycle(scene_a, loaded_b, &cycle_chain));
    EXPECT_TRUE(PackedScene::WouldCreateSceneDependencyCycle("sub/p21b5_a.jscn", loaded_b, &cycle_chain));
    EXPECT_TRUE(PackedScene::WouldCreateSceneDependencyCycle("./sub/p21b5_a.jscn", loaded_b, &cycle_chain));

    // Saving a fresh scene that references B onto A must be rejected without modifying A on disk.
    const std::string a_disk_path = project_settings.GlobalizePath(scene_a);
    std::string original_a_bytes;
    {
        std::ifstream in(a_disk_path, std::ios::binary);
        original_a_bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    {
        auto* new_a = Object::New<Node3D>();
        new_a->SetName("NewSceneA");
        Node* inst_b = loaded_b->Instantiate();
        ASSERT_NE(inst_b, nullptr);
        inst_b->SetSceneInstance(loaded_b);
        new_a->AddChild(inst_b);
        auto packed_new_a = MakeRef<PackedScene>();
        ASSERT_TRUE(packed_new_a->Pack(new_a));
        EXPECT_FALSE(ResourceSaver::Save(packed_new_a, scene_a));
        Object::Delete(new_a);
    }
    std::string after_a_bytes;
    {
        std::ifstream in(a_disk_path, std::ios::binary);
        after_a_bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    EXPECT_EQ(after_a_bytes, original_a_bytes);
    EXPECT_TRUE(ResourceLoader::Load(scene_a, "PackedScene", ResourceFormatLoader::CacheMode::Ignore).IsValid());
    EXPECT_TRUE(ResourceLoader::Load(scene_b, "PackedScene", ResourceFormatLoader::CacheMode::Ignore).IsValid());

    // 2) Multi-backslash relative reference (deep\nested\p21b5_a2.jscn) and parent traversal (..\sub\p21b5_a.jscn)
    Ref<PackedScene> loaded_a_deep = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(scene_a_deep, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
    ASSERT_TRUE(loaded_a_deep.IsValid());
    write_referencing_scene_with_raw_ext_path(scene_b, "SceneBDeep", loaded_a_deep, "deep\\nested\\p21b5_a2.jscn");
    Ref<PackedScene> loaded_b_deep = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(scene_b, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
    ASSERT_TRUE(loaded_b_deep.IsValid());
    EXPECT_TRUE(PackedScene::WouldCreateSceneDependencyCycle(scene_a_deep, loaded_b_deep, &cycle_chain));

    write_referencing_scene_with_raw_ext_path(scene_b_sub, "SceneBSub", loaded_a, "..\\sub\\p21b5_a.jscn");
    Ref<PackedScene> loaded_b_sub = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(scene_b_sub, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
    ASSERT_TRUE(loaded_b_sub.IsValid());
    EXPECT_TRUE(PackedScene::WouldCreateSceneDependencyCycle(scene_a, loaded_b_sub, &cycle_chain));
}

TEST_F(TestResourceFormatScene, p22_export_flattened_snapshot_is_self_contained_and_non_destructive) {
    using namespace gobot;

    const auto tmp_dir = std::filesystem::temp_directory_path() / "gobot_p22_flattened_snapshot_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    struct TempDirCleanup {
        std::filesystem::path dir;
        ~TempDirCleanup() {
            std::error_code cleanup_ec;
            std::filesystem::remove_all(dir, cleanup_ec);
        }
    } cleanup{tmp_dir};

    ASSERT_TRUE(project_settings.SetProjectPath(tmp_dir.string()));

    const std::string hand_path = "res://p22_hand.jscn";
    const std::string robot_path = "res://p22_robot.jscn";
    const std::string gripper_path = "res://p22_gripper.jscn";
    const std::string lost_scene_path = "res://p22_lost_sensor.jscn";
    const std::string world_path = "res://p22_world.jscn";
    const std::string snapshot_path = "res://p22_snapshot.jscn";

    // 1. Author Hand asset with a built-in PBRMaterial3D.
    {
        auto* hand = Object::New<Node3D>();
        hand->SetName("Hand");
        auto* finger = Object::New<MeshInstance3D>();
        finger->SetName("Finger");
        auto box = MakeRef<BoxMesh>();
        auto mat = MakeRef<PBRMaterial3D>();
        mat->SetAlbedo(Color(0.2f, 0.4f, 0.6f, 1.0f));
        finger->SetMesh(box);
        finger->SetMaterial(mat);
        hand->AddChild(finger);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(hand));
        ASSERT_TRUE(ResourceSaver::Save(packed, hand_path));
        Object::Delete(hand);
    }

    // 2. Author Robot asset (Motion mode Robot3D + nested Hand instance + built-in material).
    {
        Ref<PackedScene> hand_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(hand_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(hand_asset.IsValid());

        auto* robot = Object::New<Robot3D>();
        robot->SetName("G1");
        robot->SetMode(RobotMode::Assembly);

        auto* base = Object::New<Link3D>();
        base->SetName("Base");
        auto* body_mesh = Object::New<MeshInstance3D>();
        body_mesh->SetName("BodyMesh");
        body_mesh->SetMesh(MakeRef<BoxMesh>());
        auto body_mat = MakeRef<PBRMaterial3D>();
        body_mat->SetAlbedo(Color(0.15f, 0.25f, 0.35f, 1.0f));
        body_mesh->SetMaterial(body_mat);
        base->AddChild(body_mesh);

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
        wrist->SetPosition(Vector3(0.5, 0.0, 0.0));

        Node* hand_inst = hand_asset->Instantiate();
        ASSERT_NE(hand_inst, nullptr);
        hand_inst->SetSceneInstance(hand_asset);
        wrist->AddChild(hand_inst);

        auto* old_mount = Object::New<Node3D>();
        old_mount->SetName("OldMount");
        wrist->AddChild(old_mount);

        knee->AddChild(wrist);
        base->AddChild(knee);
        robot->AddChild(base);

        robot->SetMode(RobotMode::Motion);
        knee->SetJointPosition(static_cast<RealType>(0.45));

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
        Object::Delete(robot);
    }

    // 3. Author Gripper asset (mounted locally onto Robot/Base/Knee/Wrist) and LostSensor asset.
    {
        auto* gripper = Object::New<Node3D>();
        gripper->SetName("Gripper");
        auto* jaw = Object::New<Camera3D>();
        jaw->SetName("JawCam");
        jaw->SetFovy(static_cast<RealType>(50.0));
        gripper->AddChild(jaw);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(gripper));
        ASSERT_TRUE(ResourceSaver::Save(packed, gripper_path));
        Object::Delete(gripper);
    }
    {
        auto* lost = Object::New<Node3D>();
        lost->SetName("LostSensor");
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(lost));
        ASSERT_TRUE(ResourceSaver::Save(packed, lost_scene_path));
        Object::Delete(lost);
    }

    // 4. Author World with Robot instance + override + local Camera + local Gripper instance +
    //    local node under OldMount (which we'll later delete in source to create an Unresolved attachment).
    {
        Ref<PackedScene> robot_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        Ref<PackedScene> gripper_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(gripper_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        Ref<PackedScene> lost_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(lost_scene_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(robot_asset.IsValid() && gripper_asset.IsValid() && lost_asset.IsValid());

        auto* world = Object::New<Node3D>();
        world->SetName("World");

        Node* robot_inst = robot_asset->Instantiate();
        ASSERT_NE(robot_inst, nullptr);
        robot_inst->SetName("Robot_A");
        robot_inst->SetSceneInstance(robot_asset);
        world->AddChild(robot_inst);

        ASSERT_TRUE(robot_inst->SetPropertyOverride(
                NodePath("Base/Knee"), "drive_stiffness", Variant(static_cast<RealType>(80.0))));
        ASSERT_TRUE(robot_inst->SetPropertyOverride(
                NodePath("Base/Knee/Wrist/OldMount"), "position", Variant(Vector3(1.0, 2.0, 3.0))));

        Node* wrist = robot_inst->GetNodeOrNull(NodePath("Base/Knee/Wrist"));
        Node* old_mount = robot_inst->GetNodeOrNull(NodePath("Base/Knee/Wrist/OldMount"));
        ASSERT_NE(wrist, nullptr);
        ASSERT_NE(old_mount, nullptr);

        auto* rgb = Object::New<Camera3D>();
        rgb->SetName("RGBCam");
        rgb->SetFovy(static_cast<RealType>(64.0));
        wrist->AddChild(rgb);

        Node* gripper_inst = gripper_asset->Instantiate();
        ASSERT_NE(gripper_inst, nullptr);
        gripper_inst->SetSceneInstance(gripper_asset);
        wrist->AddChild(gripper_inst);
        ASSERT_TRUE(gripper_inst->SetPropertyOverride(
                NodePath("JawCam"), "fov_y", Variant(static_cast<RealType>(72.0))));

        Node* lost_inst = lost_asset->Instantiate();
        ASSERT_NE(lost_inst, nullptr);
        lost_inst->SetSceneInstance(lost_asset);
        old_mount->AddChild(lost_inst);

        auto packed_world = MakeRef<PackedScene>();
        ASSERT_TRUE(packed_world->Pack(world, PackedScene::PackMode::Authoring));
        ASSERT_TRUE(ResourceSaver::Save(packed_world, world_path));
        Object::Delete(world);
    }

    // 5. Remove OldMount from Robot source so World reload produces 1 unresolved override + 1 unresolved attachment.
    {
        Ref<PackedScene> hand_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(hand_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(hand_asset.IsValid());

        auto* robot = Object::New<Robot3D>();
        robot->SetName("G1");
        robot->SetMode(RobotMode::Assembly);

        auto* base = Object::New<Link3D>();
        base->SetName("Base");
        auto* body_mesh = Object::New<MeshInstance3D>();
        body_mesh->SetName("BodyMesh");
        body_mesh->SetMesh(MakeRef<BoxMesh>());
        auto body_mat = MakeRef<PBRMaterial3D>();
        body_mat->SetAlbedo(Color(0.15f, 0.25f, 0.35f, 1.0f));
        body_mesh->SetMaterial(body_mat);
        base->AddChild(body_mesh);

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
        wrist->SetPosition(Vector3(0.5, 0.0, 0.0));

        Node* hand_inst = hand_asset->Instantiate();
        ASSERT_NE(hand_inst, nullptr);
        hand_inst->SetSceneInstance(hand_asset);
        wrist->AddChild(hand_inst);

        knee->AddChild(wrist);
        base->AddChild(knee);
        robot->AddChild(base);
        robot->SetMode(RobotMode::Motion);
        knee->SetJointPosition(static_cast<RealType>(0.45));

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
        Object::Delete(robot);
    }

    // 6. Reload World via CacheMode::Reuse and inject a Rejected override via world JSON (or verify both Unresolved + Rejected).
    {
        const std::string world_disk = project_settings.GlobalizePath(world_path);
        std::ifstream in(world_disk);
        ASSERT_TRUE(in.is_open());
        Json doc = Json::parse(in);
        for (auto& node_json : doc["__NODES__"]) {
            if (node_json["name"] == "Robot_A") {
                node_json["overrides"]["Base/Knee"]["drive_stiffness_invalid_rejected"] = "bad";
                node_json["overrides"]["Base/Knee"]["joint_type"] = "not_a_valid_joint_type";
            }
        }
        std::ofstream out(world_disk, std::ios::trunc);
        out << doc.dump(4);
    }

    Ref<PackedScene> reloaded_world_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(reloaded_world_scene.IsValid());
    Node* world = reloaded_world_scene->Instantiate();
    ASSERT_NE(world, nullptr);

    Node* robot_a = world->GetNodeOrNull(NodePath("Robot_A"));
    auto* body_mesh = Object::PointerCastTo<MeshInstance3D>(world->GetNodeOrNull(NodePath("Robot_A/Base/BodyMesh")));
    auto* knee_before = Object::PointerCastTo<Joint3D>(world->GetNodeOrNull(NodePath("Robot_A/Base/Knee")));
    auto* wrist_before = Object::PointerCastTo<Link3D>(world->GetNodeOrNull(NodePath("Robot_A/Base/Knee/Wrist")));
    ASSERT_NE(robot_a, nullptr);
    ASSERT_NE(body_mesh, nullptr);
    ASSERT_NE(knee_before, nullptr);
    ASSERT_NE(wrist_before, nullptr);
    ASSERT_TRUE(body_mesh->GetMaterial().IsValid());

    const std::string mat_uid_before = body_mesh->GetMaterial()->GetUniqueId();
    const std::uint64_t mat_rev_before = body_mesh->GetMaterial()->GetRevision();
    const std::string mat_path_before = body_mesh->GetMaterial()->GetPath();
    const Vector3 wrist_motion_pos_before = wrist_before->GetPosition();

    // CollectReferencedScenePaths must discover G1, Hand (nested), Gripper (local nested), and LostSensor (unresolved attachment).
    std::unordered_set<std::string> referenced_paths;
    PackedScene::CollectReferencedScenePaths(world, &referenced_paths);
    EXPECT_TRUE(referenced_paths.contains(ResolveAbsoluteResourcePath(robot_path)));
    EXPECT_TRUE(referenced_paths.contains(ResolveAbsoluteResourcePath(hand_path)));
    EXPECT_TRUE(referenced_paths.contains(ResolveAbsoluteResourcePath(gripper_path)));
    EXPECT_TRUE(referenced_paths.contains(ResolveAbsoluteResourcePath(lost_scene_path)));

    // 7. Export Flattened Snapshot.
    FlattenedExportReport report;
    ASSERT_TRUE(PackedScene::ExportFlattenedSnapshot(world, snapshot_path, &report));
    EXPECT_EQ(report.flattened_instance_count, 3u); // Robot_A + inherited Hand + local Gripper
    EXPECT_GE(report.excluded_unresolved_overrides, 1u);
    EXPECT_GE(report.excluded_rejected_overrides, 1u);
    EXPECT_EQ(report.excluded_unresolved_attachments, 1u);
    EXPECT_TRUE(report.HasWarnings());

    // Non-destructive guarantees on in-memory scene & live cached sub-resources.
    EXPECT_TRUE(robot_a->GetSceneInstance().IsValid());
    EXPECT_EQ(robot_a->GetUnresolvedInstanceAttachments().size(), 1u);
    EXPECT_EQ(body_mesh->GetMaterial()->GetUniqueId(), mat_uid_before);
    EXPECT_EQ(body_mesh->GetMaterial()->GetRevision(), mat_rev_before);
    EXPECT_EQ(body_mesh->GetMaterial()->GetPath(), mat_path_before);

    // Inspect exported JSON directly: zero instance / parent_subpath / overrides / PackedScene ext resources.
    {
        std::ifstream in(project_settings.GlobalizePath(snapshot_path));
        ASSERT_TRUE(in.is_open());
        const Json snap_json = Json::parse(in);
        EXPECT_EQ(snap_json["__VERSION__"], kSceneDocumentCurrentVersion);
        for (const auto& ext : snap_json["__EXT_RESOURCES__"]) {
            EXPECT_NE(ext["__TYPE__"], "PackedScene");
        }
        bool found_rgb = false;
        bool found_jaw = false;
        bool found_finger = false;
        for (const auto& node_json : snap_json["__NODES__"]) {
            EXPECT_FALSE(node_json.contains("instance"));
            EXPECT_FALSE(node_json.contains("parent_subpath"));
            EXPECT_FALSE(node_json.contains("overrides"));
            if (node_json["name"] == "RGBCam") found_rgb = true;
            if (node_json["name"] == "JawCam") found_jaw = true;
            if (node_json["name"] == "Finger") found_finger = true;
        }
        EXPECT_TRUE(found_rgb);
        EXPECT_TRUE(found_jaw);
        EXPECT_TRUE(found_finger);
    }

    // 8. Mutate source Robot, Hand, and Gripper assets on disk AFTER snapshot export.
    {
        auto* hand = Object::New<Node3D>();
        hand->SetName("Hand");
        auto* finger = Object::New<MeshInstance3D>();
        finger->SetName("Finger");
        auto mat = MakeRef<PBRMaterial3D>();
        mat->SetAlbedo(Color(0.99f, 0.01f, 0.01f, 1.0f));
        finger->SetMesh(MakeRef<BoxMesh>());
        finger->SetMaterial(mat);
        hand->AddChild(finger);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(hand));
        ASSERT_TRUE(ResourceSaver::Save(packed, hand_path));
        Object::Delete(hand);
    }
    {
        auto* gripper = Object::New<Node3D>();
        gripper->SetName("Gripper");
        auto* jaw = Object::New<Camera3D>();
        jaw->SetName("JawCam");
        jaw->SetFovy(static_cast<RealType>(12.0));
        gripper->AddChild(jaw);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(gripper));
        ASSERT_TRUE(ResourceSaver::Save(packed, gripper_path));
        Object::Delete(gripper);
    }
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("G1");
        auto* base = Object::New<Link3D>();
        base->SetName("Base");
        auto* knee = Object::New<Joint3D>();
        knee->SetName("Knee");
        knee->SetDriveStiffness(static_cast<RealType>(999.0));
        base->AddChild(knee);
        robot->AddChild(base);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
        Object::Delete(robot);
    }

    // 9. Reload flattened snapshot with CacheMode::Ignore and verify 100% independence & Motion pose fidelity.
    Ref<PackedScene> loaded_snapshot = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(snapshot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(loaded_snapshot.IsValid());
    Node* snap_root = loaded_snapshot->Instantiate();
    ASSERT_NE(snap_root, nullptr);

    auto* snap_robot = Object::PointerCastTo<Robot3D>(snap_root->GetNodeOrNull(NodePath("Robot_A")));
    auto* snap_knee = Object::PointerCastTo<Joint3D>(snap_root->GetNodeOrNull(NodePath("Robot_A/Base/Knee")));
    auto* snap_wrist = Object::PointerCastTo<Link3D>(snap_root->GetNodeOrNull(NodePath("Robot_A/Base/Knee/Wrist")));
    auto* snap_finger = Object::PointerCastTo<MeshInstance3D>(snap_root->GetNodeOrNull(NodePath("Robot_A/Base/Knee/Wrist/Hand/Finger")));
    auto* snap_rgb = Object::PointerCastTo<Camera3D>(snap_root->GetNodeOrNull(NodePath("Robot_A/Base/Knee/Wrist/RGBCam")));
    auto* snap_jaw = Object::PointerCastTo<Camera3D>(snap_root->GetNodeOrNull(NodePath("Robot_A/Base/Knee/Wrist/Gripper/JawCam")));
    ASSERT_NE(snap_robot, nullptr);
    ASSERT_NE(snap_knee, nullptr);
    ASSERT_NE(snap_wrist, nullptr);
    ASSERT_NE(snap_finger, nullptr);
    ASSERT_NE(snap_rgb, nullptr);
    ASSERT_NE(snap_jaw, nullptr);

    EXPECT_FALSE(snap_robot->GetSceneInstance().IsValid());
    EXPECT_EQ(snap_robot->GetMode(), RobotMode::Motion);
    EXPECT_NEAR(snap_knee->GetDriveStiffness(), static_cast<RealType>(80.0), CMP_EPSILON);
    EXPECT_NEAR(snap_knee->GetJointPosition(), static_cast<RealType>(0.45), CMP_EPSILON);
    EXPECT_TRUE(snap_wrist->GetPosition().isApprox(wrist_motion_pos_before, static_cast<RealType>(1e-4)));
    EXPECT_NEAR(snap_rgb->GetFovy(), static_cast<RealType>(64.0), CMP_EPSILON);
    EXPECT_NEAR(snap_jaw->GetFovy(), static_cast<RealType>(72.0), CMP_EPSILON);
    auto snap_finger_mat = dynamic_pointer_cast<PBRMaterial3D>(snap_finger->GetMaterial());
    ASSERT_TRUE(snap_finger_mat.IsValid());
    EXPECT_NEAR(snap_finger_mat->GetAlbedo().red(), 0.2f, 1e-4f);

    // Switching flattened snapshot robot back to Assembly restores exact assembly offset (no double-offset).
    snap_robot->SetMode(RobotMode::Assembly);
    EXPECT_TRUE(snap_wrist->GetPosition().isApprox(Vector3(0.5, 0.0, 0.0), static_cast<RealType>(1e-4)));

    Object::Delete(snap_root);
    Object::Delete(world);
}

TEST_F(TestResourceFormatScene, p22_4_case_insensitive_jscn_save_and_on_disk_referenced_scene_paths) {
    using namespace gobot;

    // 1. Uppercase .JSCN save & ExportFlattenedSnapshot must write __META_TYPE__ == "SCENE" and reload cleanly.
    const std::string upper_scene_path = "res://p22_4_upper_scene.JSCN";
    const std::string upper_snapshot_path = "res://p22_4_upper_snapshot.JSCN";
    {
        auto* root = Object::New<Node3D>();
        root->SetName("UpperRoot");
        auto* child = Object::New<Camera3D>();
        child->SetName("UpperCam");
        child->SetFovy(static_cast<RealType>(63.0));
        root->AddChild(child);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(root));
        ASSERT_TRUE(ResourceSaver::Save(packed, upper_scene_path));
        ASSERT_TRUE(PackedScene::ExportFlattenedSnapshot(root, upper_snapshot_path));
        Object::Delete(root);
    }

    for (const std::string& p : {upper_scene_path, upper_snapshot_path}) {
        std::ifstream in(project_settings.GlobalizePath(p));
        ASSERT_TRUE(in.is_open());
        const Json doc = Json::parse(in);
        EXPECT_EQ(doc.at("__META_TYPE__").get<std::string>(), "SCENE");
        EXPECT_EQ(doc.at("__NODES__").size(), 2u);

        Ref<PackedScene> reloaded = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(p, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(reloaded.IsValid());
        Node* inst = reloaded->Instantiate();
        ASSERT_NE(inst, nullptr);
        EXPECT_EQ(inst->GetName(), "UpperRoot");
        auto* cam = Object::PointerCastTo<Camera3D>(inst->GetNodeOrNull(NodePath("UpperCam")));
        ASSERT_NE(cam, nullptr);
        EXPECT_NEAR(cam->GetFovy(), static_cast<RealType>(63.0), CMP_EPSILON);
        Object::Delete(inst);
    }

    // Saving a non-PackedScene resource to uppercase .JSCN must be rejected consistently.
    auto mat = MakeRef<PBRMaterial3D>();
    EXPECT_FALSE(ResourceSaver::Save(mat, "res://p22_4_not_a_scene.JSCN"));

    // 2. CollectReferencedScenePaths merges BOTH in-memory SceneState AND fresh recursive on-disk
    //    dependencies (including transitive links & backslash relative paths), and terminates on cycles.
    const std::string tip_path = "res://p22_4_tip.jscn";
    const std::string hand_old_path = "res://p22_4_hand_old.jscn";
    const std::string hand_new_path = "res://sub/p22_4_hand_new.jscn";
    const std::string robot_path = "res://sub/p22_4_robot.jscn";

    auto save_simple_node = [](const std::string& path, const std::string& name) {
        auto* n = Object::New<Node3D>();
        n->SetName(name);
        auto p = MakeRef<PackedScene>();
        ASSERT_TRUE(p->Pack(n));
        ASSERT_TRUE(ResourceSaver::Save(p, path));
        Object::Delete(n);
    };
    save_simple_node(tip_path, "Tip");
    save_simple_node(hand_old_path, "HandOld");
    {
        Ref<PackedScene> tip_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(tip_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(tip_asset.IsValid());
        tip_asset->SetPathWithoutCache(tip_path);
        auto* hand_new = Object::New<Node3D>();
        hand_new->SetName("HandNew");
        Node* tip_inst = tip_asset->Instantiate();
        tip_inst->SetSceneInstance(tip_asset);
        hand_new->AddChild(tip_inst);
        auto p = MakeRef<PackedScene>();
        ASSERT_TRUE(p->Pack(hand_new));
        ASSERT_TRUE(ResourceSaver::Save(p, hand_new_path));
        Object::Delete(hand_new);
    }
    {
        Ref<PackedScene> hand_old_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(hand_old_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(hand_old_asset.IsValid());
        hand_old_asset->SetPathWithoutCache(hand_old_path);
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        Node* hand_inst = hand_old_asset->Instantiate();
        hand_inst->SetSceneInstance(hand_old_asset);
        robot->AddChild(hand_inst);
        auto p = MakeRef<PackedScene>();
        ASSERT_TRUE(p->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(p, robot_path));
        Object::Delete(robot);
    }

    // Load Robot into memory while it still points to HandOld.
    Ref<PackedScene> stale_robot = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(stale_robot.IsValid());
    stale_robot->SetPathWithoutCache(robot_path);

    // Externally update Robot.jscn on disk so it now references HandNew (via relative path with backslash)
    // which transitively references Tip.jscn!
    {
        std::ifstream in(project_settings.GlobalizePath(robot_path));
        ASSERT_TRUE(in.is_open());
        Json doc = Json::parse(in);
        ASSERT_TRUE(doc.contains("__EXT_RESOURCES__") && doc["__EXT_RESOURCES__"].is_array());
        ASSERT_EQ(doc["__EXT_RESOURCES__"].size(), 1u);
        doc["__EXT_RESOURCES__"][0]["__PATH__"] = ".\\p22_4_hand_new.jscn";
        std::ofstream out(project_settings.GlobalizePath(robot_path), std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out << doc.dump(2);
    }

    std::unordered_set<std::string> referenced;
    PackedScene::CollectReferencedScenePaths(stale_robot, &referenced);
    EXPECT_TRUE(referenced.contains(ResolveAbsoluteResourcePath(robot_path)));
    EXPECT_TRUE(referenced.contains(ResolveAbsoluteResourcePath(hand_old_path)));
    EXPECT_TRUE(referenced.contains(ResolveAbsoluteResourcePath(hand_new_path)));
    EXPECT_TRUE(referenced.contains(ResolveAbsoluteResourcePath(tip_path)));

    std::unordered_set<std::string> referenced_from_path;
    PackedScene::CollectReferencedScenePaths(robot_path, &referenced_from_path);
    EXPECT_TRUE(referenced_from_path.contains(ResolveAbsoluteResourcePath(robot_path)));
    EXPECT_FALSE(referenced_from_path.contains(ResolveAbsoluteResourcePath(hand_old_path)));
    EXPECT_TRUE(referenced_from_path.contains(ResolveAbsoluteResourcePath(hand_new_path)));
    EXPECT_TRUE(referenced_from_path.contains(ResolveAbsoluteResourcePath(tip_path)));
}

TEST_F(TestResourceFormatScene,
       p22_6_symlink_aliases_across_directories_collect_all_deps_detect_cycles_and_stop_symlink_loops) {
    using namespace gobot;

    const std::filesystem::path root_dir(project_settings.GetProjectPath());
    const std::filesystem::path base_dir = root_dir / "p22_6_symlink_alias";
    std::error_code ec;
    std::filesystem::remove_all(base_dir, ec);
    std::filesystem::create_directories(base_dir / "A", ec);
    std::filesystem::create_directories(base_dir / "B", ec);
    std::filesystem::create_directories(base_dir / "loop_dir", ec);
    ASSERT_FALSE(ec);
    struct ScopedDirCleanup {
        std::filesystem::path dir;
        ~ScopedDirCleanup() {
            std::error_code cleanup_ec;
            std::filesystem::remove_all(dir, cleanup_ec);
        }
    } dir_cleanup{base_dir};

    auto save_simple_scene = [](const std::string& path, const std::string& root_name, const std::string& child_name) {
        auto* root = Object::New<Node3D>();
        root->SetName(root_name);
        if (!child_name.empty()) {
            auto* child = Object::New<Node3D>();
            child->SetName(child_name);
            root->AddChild(child);
        }
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(root));
        ASSERT_TRUE(ResourceSaver::Save(packed, path));
        Object::Delete(root);
    };

    const std::string hand_a_path = "res://p22_6_symlink_alias/A/Hand.jscn";
    const std::string hand_b_path = "res://p22_6_symlink_alias/B/Hand.jscn";
    const std::string shared_path = "res://p22_6_symlink_alias/shared.jscn";
    const std::string robot_a_path = "res://p22_6_symlink_alias/A/Robot.jscn";
    const std::string robot_b_path = "res://p22_6_symlink_alias/B/Robot.jscn";
    const std::string world_ab_path = "res://p22_6_symlink_alias/WorldAB.jscn";
    const std::string world_ba_path = "res://p22_6_symlink_alias/WorldBA.jscn";

    save_simple_scene(hand_a_path, "Hand", "TipA");
    save_simple_scene(hand_b_path, "Hand", "TipB");

    // shared.jscn references relative "Hand.jscn", which resolves to A/Hand.jscn when accessed
    // through A/Robot.jscn and B/Hand.jscn when accessed through B/Robot.jscn.
    {
        Ref<PackedScene> hand_a = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(hand_a_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(hand_a.IsValid());
        hand_a->SetPathWithoutCache(hand_a_path);
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        Node* hand_inst = hand_a->Instantiate();
        ASSERT_NE(hand_inst, nullptr);
        hand_inst->SetSceneInstance(hand_a);
        robot->AddChild(hand_inst);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, shared_path));
        Object::Delete(robot);

        std::ifstream in(project_settings.GlobalizePath(shared_path));
        ASSERT_TRUE(in.is_open());
        Json doc = Json::parse(in);
        ASSERT_TRUE(doc.contains("__EXT_RESOURCES__") && doc["__EXT_RESOURCES__"].is_array());
        ASSERT_EQ(doc["__EXT_RESOURCES__"].size(), 1u);
        doc["__EXT_RESOURCES__"][0]["__PATH__"] = "Hand.jscn";
        std::ofstream out(project_settings.GlobalizePath(shared_path), std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out << doc.dump(2);
    }

    std::filesystem::create_symlink("../shared.jscn", base_dir / "A" / "Robot.jscn", ec);
    if (ec) {
        GTEST_SKIP() << "Filesystem does not support symlinks: " << ec.message();
    }
    std::filesystem::create_symlink("../shared.jscn", base_dir / "B" / "Robot.jscn", ec);
    ASSERT_FALSE(ec);

    auto write_world_with_order = [&](const std::string& world_path,
                                      const std::string& first_robot_path,
                                      const std::string& second_robot_path) {
        Ref<PackedScene> first = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(first_robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        Ref<PackedScene> second = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(second_robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(first.IsValid());
        ASSERT_TRUE(second.IsValid());
        first->SetPathWithoutCache(first_robot_path);
        second->SetPathWithoutCache(second_robot_path);

        auto* world = Object::New<Node3D>();
        world->SetName("World");
        Node* r1 = first->Instantiate();
        Node* r2 = second->Instantiate();
        ASSERT_NE(r1, nullptr);
        ASSERT_NE(r2, nullptr);
        r1->SetName("RobotFirst");
        r2->SetName("RobotSecond");
        r1->SetSceneInstance(first);
        r2->SetSceneInstance(second);
        world->AddChild(r1);
        world->AddChild(r2);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(world));
        ASSERT_TRUE(ResourceSaver::Save(packed, world_path));
        Object::Delete(world);
    };

    write_world_with_order(world_ab_path, robot_a_path, robot_b_path);
    write_world_with_order(world_ba_path, robot_b_path, robot_a_path);

    // 1. Both A -> B and B -> A dependency scans MUST discover both A/Hand.jscn and B/Hand.jscn.
    for (const std::string& world_path : {world_ab_path, world_ba_path}) {
        std::unordered_set<std::string> refs;
        PackedScene::CollectReferencedScenePaths(world_path, &refs);
        EXPECT_TRUE(refs.contains(ResolveAbsoluteResourcePath(world_path)));
        EXPECT_TRUE(refs.contains(ResolveAbsoluteResourcePath(shared_path)));
        EXPECT_TRUE(refs.contains(ResolveAbsoluteResourcePath(hand_a_path)));
        EXPECT_TRUE(refs.contains(ResolveAbsoluteResourcePath(hand_b_path)));
    }

    // 2. Cached (CacheMode::Reuse) symlinked PackedScene has GetResolvedPath() == shared.jscn,
    //    yet CollectReferencedScenePaths(scene) MUST scan via logical path A/Robot.jscn so A/Hand.jscn
    //    is discovered.
    {
        Ref<PackedScene> cached_robot_a = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(robot_a_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(cached_robot_a.IsValid());
        std::unordered_set<std::string> cached_refs;
        PackedScene::CollectReferencedScenePaths(cached_robot_a, &cached_refs);
        EXPECT_TRUE(cached_refs.contains(ResolveAbsoluteResourcePath(shared_path)));
        EXPECT_TRUE(cached_refs.contains(ResolveAbsoluteResourcePath(hand_a_path)));
    }

    // 3. Cycle detection through symlink aliases: when B/Hand.jscn tries to reference WorldAB.jscn
    //    (which lists acyclic A/Robot.jscn BEFORE B/Robot.jscn), ResourceSaver MUST reject saving
    //    the cycle; and if B/Hand.jscn is externally edited on disk to reference WorldAB.jscn,
    //    WouldDependencyPathCreateSceneCycle MUST still detect OuterAB -> B/Robot -> B/Hand -> WorldAB.
    {
        const std::string outer_path = "res://p22_6_symlink_alias/OuterAB.jscn";
        write_world_with_order(outer_path, robot_a_path, robot_b_path);

        Ref<PackedScene> world_ab = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(world_ab_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(world_ab.IsValid());
        world_ab->SetPathWithoutCache(world_ab_path);
        auto* cyclic_hand = Object::New<Node3D>();
        cyclic_hand->SetName("Hand");
        auto* dummy_inst = Object::New<Node3D>();
        dummy_inst->SetName("BackRef");
        dummy_inst->SetSceneInstance(world_ab);
        cyclic_hand->AddChild(dummy_inst);
        auto packed_hand = MakeRef<PackedScene>();
        ASSERT_TRUE(packed_hand->Pack(cyclic_hand));
        EXPECT_FALSE(ResourceSaver::Save(packed_hand, hand_b_path));
        Object::Delete(cyclic_hand);

        // Simulate an external on-disk edit making B/Hand.jscn reference WorldAB.jscn.
        Json cyclic_hand_doc = {
                {"__VERSION__", kSceneDocumentCurrentVersion},
                {"__META_TYPE__", "SCENE"},
                {"__TYPE__", "PackedScene"},
                {"__EXT_RESOURCES__", Json::array({
                        {{"__ID__", "1"}, {"__TYPE__", "PackedScene"}, {"__PATH__", "../WorldAB.jscn"}}
                })},
                {"__SUB_RESOURCES__", Json::array()},
                {"__NODES__", Json::array({
                        {{"type", "Node3D"}, {"name", "Hand"}, {"parent", -1}},
                        {{"type", "Node3D"}, {"name", "BackRef"}, {"parent", 0}, {"instance", "ExtResource(1)"}}
                })}
        };
        std::ofstream out(project_settings.GlobalizePath(hand_b_path), std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out << cyclic_hand_doc.dump(2);
        out.close();

        std::string cycle_chain;
        EXPECT_TRUE(PackedScene::WouldDependencyPathCreateSceneCycle(
                world_ab_path, outer_path, &cycle_chain));
        EXPECT_NE(cycle_chain.find("B/Robot.jscn"), std::string::npos);
        EXPECT_NE(cycle_chain.find("B/Hand.jscn"), std::string::npos);
    }

    // 4. Directory symlink cycle (loop_dir/sub -> .) MUST terminate cleanly while still collecting
    //    sibling dependencies.
    {
        const std::string loop_scene = "res://p22_6_symlink_alias/loop_dir/Loop.jscn";
        const std::string sibling_scene = "res://p22_6_symlink_alias/loop_dir/Sibling.jscn";
        save_simple_scene(sibling_scene, "Sibling", "");

        std::filesystem::create_symlink(".", base_dir / "loop_dir" / "sub", ec);
        ASSERT_FALSE(ec);

        Json loop_doc = {
                {"__VERSION__", kSceneDocumentCurrentVersion},
                {"__META_TYPE__", "SCENE"},
                {"__TYPE__", "PackedScene"},
                {"__EXT_RESOURCES__", Json::array({
                        {{"__ID__", "1"}, {"__TYPE__", "PackedScene"}, {"__PATH__", "sub/Loop.jscn"}},
                        {{"__ID__", "2"}, {"__TYPE__", "PackedScene"}, {"__PATH__", "Sibling.jscn"}}
                })},
                {"__SUB_RESOURCES__", Json::array()},
                {"__NODES__", Json::array({
                        {{"type", "Node3D"}, {"name", "LoopRoot"}, {"parent", -1}}
                })}
        };
        std::ofstream out(project_settings.GlobalizePath(loop_scene), std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out << loop_doc.dump(2);
        out.close();

        std::unordered_set<std::string> loop_refs;
        std::string loop_error;
        EXPECT_FALSE(PackedScene::CollectReferencedScenePaths(loop_scene, &loop_refs, &loop_error));
        EXPECT_FALSE(loop_error.empty());
        EXPECT_TRUE(loop_refs.contains(ResolveAbsoluteResourcePath(loop_scene)));
        EXPECT_TRUE(loop_refs.contains(ResolveAbsoluteResourcePath(sibling_scene)));

        std::string loop_cycle_chain;
        EXPECT_TRUE(PackedScene::WouldDependencyPathCreateSceneCycle(
                sibling_scene, loop_scene, &loop_cycle_chain));
        EXPECT_NE(loop_cycle_chain.find("unbounded symlink recursion"), std::string::npos);
    }
}

TEST_F(TestResourceFormatScene,
       p22_7_nested_directory_symlink_aliases_with_dotdot_and_fail_closed_unbounded_scans) {
    using namespace gobot;

    const std::filesystem::path root_dir(project_settings.GetProjectPath());
    const std::filesystem::path base_dir = root_dir / "p22_7_nested_symlink";
    std::error_code ec;
    std::filesystem::remove_all(base_dir, ec);
    std::filesystem::create_directories(base_dir / "shared", ec);
    std::filesystem::create_directories(base_dir / "X" / "Y", ec);
    std::filesystem::create_directories(base_dir / "Next", ec);
    std::filesystem::create_directories(base_dir / "grow_shared", ec);
    std::filesystem::create_directories(base_dir / "G" / "D" / "D" / "E", ec);
    std::filesystem::create_directories(base_dir / "dotdot_loop" / "P" / "Q", ec);
    std::filesystem::create_directories(base_dir / "deep_chain", ec);
    std::filesystem::create_directories(base_dir / "eloop_dir", ec);
    ASSERT_FALSE(ec);
    struct ScopedDirCleanup {
        std::filesystem::path dir;
        ~ScopedDirCleanup() {
            std::error_code cleanup_ec;
            std::filesystem::remove_all(dir, cleanup_ec);
        }
    } dir_cleanup{base_dir};

    auto write_scene_json = [&](const std::string& res_path,
                                const std::string& root_name,
                                const std::string& child_name,
                                const std::vector<std::string>& ext_scene_paths) {
        Json ext_resources = Json::array();
        Json nodes = Json::array({
                {{"type", "Node3D"}, {"name", root_name}, {"parent", -1}}
        });
        if (!child_name.empty()) {
            nodes.push_back({{"type", "Node3D"}, {"name", child_name}, {"parent", 0}});
        }
        for (std::size_t i = 0; i < ext_scene_paths.size(); ++i) {
            const std::string id = std::to_string(i + 1);
            ext_resources.push_back({
                    {"__ID__", id},
                    {"__TYPE__", "PackedScene"},
                    {"__PATH__", ext_scene_paths[i]}
            });
            nodes.push_back({
                    {"type", "Node3D"},
                    {"name", i == 0 ? "Hand" : ("Hand" + std::to_string(i + 1))},
                    {"parent", 0},
                    {"instance", "ExtResource(" + id + ")"}
            });
        }
        Json doc = {
                {"__VERSION__", kSceneDocumentCurrentVersion},
                {"__META_TYPE__", "SCENE"},
                {"__TYPE__", "PackedScene"},
                {"__EXT_RESOURCES__", ext_resources},
                {"__SUB_RESOURCES__", Json::array()},
                {"__NODES__", nodes}
        };
        const std::string global_path = project_settings.GlobalizePath(res_path);
        std::filesystem::create_directories(std::filesystem::path(global_path).parent_path(), ec);
        std::ofstream out(global_path, std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out << doc.dump(2);
    };

    // 1. Finite nested directory symlink alias with `..`:
    //    World -> X/Y/link/Robot.jscn -> X/Next/Robot.jscn -> Next/Robot.jscn
    //    where X/Y/link -> ../../shared and X/Next -> ../shared both map to shared/Robot.jscn.
    std::filesystem::create_directory_symlink("../../shared", base_dir / "X" / "Y" / "link", ec);
    if (ec) {
        GTEST_SKIP() << "Filesystem does not support directory symlinks: " << ec.message();
    }
    std::filesystem::create_directory_symlink("../shared", base_dir / "X" / "Next", ec);
    ASSERT_FALSE(ec);

    const std::string world_path = "res://p22_7_nested_symlink/World.jscn";
    const std::string shared_robot_path = "res://p22_7_nested_symlink/shared/Robot.jscn";
    const std::string next_robot_path = "res://p22_7_nested_symlink/Next/Robot.jscn";
    write_scene_json(next_robot_path, "Hand", "Tip", {});
    write_scene_json(shared_robot_path, "Robot", "", {"../../Next/Robot.jscn"});
    write_scene_json(world_path, "World", "", {"X/Y/link/Robot.jscn"});

    {
        Ref<PackedScene> fresh = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(fresh.IsValid());
        Node* root = fresh->Instantiate();
        ASSERT_NE(root, nullptr);
        EXPECT_NE(root->GetNodeOrNull(NodePath("Hand/Hand/Hand/Tip")), nullptr);
        Object::Delete(root);

        std::unordered_set<std::string> refs;
        std::string scan_err;
        EXPECT_TRUE(PackedScene::CollectReferencedScenePaths(world_path, &refs, &scan_err)) << scan_err;
        EXPECT_TRUE(scan_err.empty());
        EXPECT_TRUE(refs.contains(ResolveAbsoluteResourcePath(world_path)));
        EXPECT_TRUE(refs.contains(ResolveAbsoluteResourcePath(shared_robot_path)));
        EXPECT_TRUE(refs.contains(ResolveAbsoluteResourcePath(next_robot_path)));

        std::string cycle_chain;
        EXPECT_TRUE(PackedScene::WouldDependencyPathCreateSceneCycle(
                next_robot_path, world_path, &cycle_chain));
        EXPECT_NE(cycle_chain.find("X/Y/link/Robot.jscn"), std::string::npos);
        EXPECT_NE(cycle_chain.find("X/Next/Robot.jscn"), std::string::npos);
        EXPECT_NE(cycle_chain.find("Next/Robot.jscn"), std::string::npos);

        // Saving Next/Robot.jscn referencing World.jscn MUST be rejected as a cycle.
        Ref<PackedScene> world_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(world_asset.IsValid());
        world_asset->SetPathWithoutCache(world_path);
        auto* cyclic_next = Object::New<Node3D>();
        cyclic_next->SetName("Hand");
        auto* world_inst = Object::New<Node3D>();
        world_inst->SetName("BackWorld");
        world_inst->SetSceneInstance(world_asset);
        cyclic_next->AddChild(world_inst);
        auto packed_next = MakeRef<PackedScene>();
        ASSERT_TRUE(packed_next->Pack(cyclic_next));
        EXPECT_FALSE(ResourceSaver::Save(packed_next, next_robot_path));
        Object::Delete(cyclic_next);
    }

    // 2. Growing finite nested directory symlink alias:
    //    GrowWorld -> G/link1/Robot.jscn (depth 3) -> G/D/E/Robot.jscn (depth 4, same physical file)
    //    -> G/D/D/E/Robot.jscn (depth 5, leaf). Must NOT trigger pumping false positive.
    {
        std::filesystem::create_directory_symlink("../grow_shared", base_dir / "G" / "link1", ec);
        ASSERT_FALSE(ec);
        std::filesystem::create_directory_symlink("../../grow_shared", base_dir / "G" / "D" / "E", ec);
        ASSERT_FALSE(ec);

        const std::string grow_world = "res://p22_7_nested_symlink/GrowWorld.jscn";
        const std::string grow_shared = "res://p22_7_nested_symlink/grow_shared/Robot.jscn";
        const std::string grow_leaf = "res://p22_7_nested_symlink/G/D/D/E/Robot.jscn";
        write_scene_json(grow_leaf, "Leaf", "Tip", {});
        write_scene_json(grow_shared, "Robot", "", {"../D/E/Robot.jscn"});
        write_scene_json(grow_world, "World", "", {"G/link1/Robot.jscn"});

        std::unordered_set<std::string> refs;
        std::string scan_err;
        EXPECT_TRUE(PackedScene::CollectReferencedScenePaths(grow_world, &refs, &scan_err)) << scan_err;
        EXPECT_TRUE(refs.contains(ResolveAbsoluteResourcePath(grow_leaf)));
        EXPECT_TRUE(PackedScene::WouldDependencyPathCreateSceneCycle(grow_leaf, grow_world, nullptr));
    }

    // 3. Infinite directory symlink loop using `..`:
    //    P/Q/link -> ../../P, P/Q/Loop.jscn references "../Q/link/Q/Loop.jscn" and "Sibling.jscn".
    //    Must terminate immediately, return false (incomplete scan), collect Sibling.jscn, and fail closed.
    {
        std::filesystem::create_directory_symlink(
                "../../P", base_dir / "dotdot_loop" / "P" / "Q" / "link", ec);
        ASSERT_FALSE(ec);

        const std::string loop_scene = "res://p22_7_nested_symlink/dotdot_loop/P/Q/Loop.jscn";
        const std::string sibling_scene = "res://p22_7_nested_symlink/dotdot_loop/P/Q/Sibling.jscn";
        write_scene_json(sibling_scene, "Sibling", "", {});
        write_scene_json(loop_scene, "Loop", "", {"../Q/link/Q/Loop.jscn", "Sibling.jscn"});

        std::unordered_set<std::string> refs;
        std::string scan_err;
        EXPECT_FALSE(PackedScene::CollectReferencedScenePaths(loop_scene, &refs, &scan_err));
        EXPECT_FALSE(scan_err.empty());
        EXPECT_TRUE(refs.contains(ResolveAbsoluteResourcePath(loop_scene)));
        EXPECT_TRUE(refs.contains(ResolveAbsoluteResourcePath(sibling_scene)));

        std::string cycle_chain;
        EXPECT_TRUE(PackedScene::WouldDependencyPathCreateSceneCycle(
                sibling_scene, loop_scene, &cycle_chain));
        EXPECT_NE(cycle_chain.find("unbounded symlink recursion"), std::string::npos);
    }

    // 4. Depth-limit fail-closed (>128 finite chain) and ELOOP file symlink loop fail-closed.
    {
        constexpr int kDeepCount = 132;
        for (int i = 0; i < kDeepCount; ++i) {
            const std::string path =
                    "res://p22_7_nested_symlink/deep_chain/s_" + std::to_string(i) + ".jscn";
            std::vector<std::string> deps;
            if (i + 1 < kDeepCount) {
                deps.push_back("s_" + std::to_string(i + 1) + ".jscn");
            }
            write_scene_json(path, "S" + std::to_string(i), "", deps);
        }
        const std::string head_path = "res://p22_7_nested_symlink/deep_chain/s_0.jscn";
        const std::string unrelated_path = "res://p22_7_nested_symlink/deep_chain/Unrelated.jscn";
        write_scene_json(unrelated_path, "Unrelated", "", {});

        std::unordered_set<std::string> refs;
        std::string scan_err;
        EXPECT_FALSE(PackedScene::CollectReferencedScenePaths(head_path, &refs, &scan_err));
        EXPECT_NE(scan_err.find("depth limit"), std::string::npos);

        std::string cycle_chain;
        EXPECT_TRUE(PackedScene::WouldDependencyPathCreateSceneCycle(
                unrelated_path, head_path, &cycle_chain));
        EXPECT_NE(cycle_chain.find("depth limit"), std::string::npos);
    }
    {
        std::filesystem::create_symlink("bad_b.jscn", base_dir / "eloop_dir" / "bad_a.jscn", ec);
        ASSERT_FALSE(ec);
        std::filesystem::create_symlink("bad_a.jscn", base_dir / "eloop_dir" / "bad_b.jscn", ec);
        ASSERT_FALSE(ec);

        const std::string eloop_world = "res://p22_7_nested_symlink/eloop_dir/EloopWorld.jscn";
        const std::string other_path = "res://p22_7_nested_symlink/eloop_dir/Other.jscn";
        write_scene_json(eloop_world, "EloopWorld", "", {"bad_a.jscn"});
        write_scene_json(other_path, "Other", "", {});

        std::unordered_set<std::string> refs;
        std::string scan_err;
        EXPECT_FALSE(PackedScene::CollectReferencedScenePaths(eloop_world, &refs, &scan_err));
        EXPECT_FALSE(scan_err.empty());
        EXPECT_TRUE(PackedScene::WouldDependencyPathCreateSceneCycle(
                other_path, eloop_world, nullptr));
    }
}

TEST_F(TestResourceFormatScene,
       p22_8_dependency_scan_and_save_reject_existing_cycles_missing_deps_and_malformed_ext_resources) {
    using namespace gobot;

    const std::filesystem::path root_dir(project_settings.GetProjectPath());
    const std::filesystem::path base_dir = root_dir / "p22_8_dep_validation";
    std::error_code ec;
    std::filesystem::remove_all(base_dir, ec);
    std::filesystem::create_directories(base_dir / "sub", ec);
    ASSERT_FALSE(ec);

    auto read_bytes = [&](const std::string& res_path) -> std::string {
        std::ifstream in(project_settings.GlobalizePath(res_path), std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    };
    auto write_text = [&](const std::string& res_path, const std::string& content) {
        const std::filesystem::path disk_path(project_settings.GlobalizePath(res_path));
        std::filesystem::create_directories(disk_path.parent_path(), ec);
        std::ofstream out(disk_path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open()) << disk_path;
        out << content;
        ASSERT_TRUE(out.good());
    };
    auto save_simple_scene = [&](const std::string& res_path,
                                 const std::string& root_name,
                                 const std::vector<std::string>& child_scene_paths) {
        auto* root = Object::New<Node3D>();
        root->SetName(root_name);
        for (std::size_t i = 0; i < child_scene_paths.size(); ++i) {
            Ref<PackedScene> child_asset = dynamic_pointer_cast<PackedScene>(
                    ResourceLoader::Load(
                            child_scene_paths[i], "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
            ASSERT_TRUE(child_asset.IsValid()) << child_scene_paths[i];
            child_asset->SetPathWithoutCache(child_scene_paths[i]);
            Node* inst = child_asset->Instantiate();
            ASSERT_NE(inst, nullptr);
            inst->SetName("Child_" + std::to_string(i));
            inst->SetSceneInstance(child_asset);
            root->AddChild(inst);
        }
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(root));
        ASSERT_TRUE(ResourceSaver::Save(packed, res_path));
        Object::Delete(root);
    };

    const std::string hand_path = "res://p22_8_dep_validation/Hand.jscn";
    const std::string sibling_path = "res://p22_8_dep_validation/Sibling.jscn";
    const std::string robot_path = "res://p22_8_dep_validation/sub/Robot.jscn";
    const std::string world_path = "res://p22_8_dep_validation/World.jscn";
    const std::string snapshot_path = "res://p22_8_dep_validation/Snapshot.jscn";

    save_simple_scene(hand_path, "Hand", {});
    save_simple_scene(sibling_path, "Sibling", {});
    save_simple_scene(robot_path, "Robot", {hand_path, sibling_path});
    save_simple_scene(world_path, "World", {robot_path});

    const std::string hand_bytes_before = read_bytes(hand_path);
    const std::string robot_bytes_before = read_bytes(robot_path);

    // Load World -> Robot -> {Hand, Sibling} while healthy, then pack an authoring copy in memory.
    Ref<PackedScene> loaded_world = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(loaded_world.IsValid());
    Node* live_world = loaded_world->Instantiate();
    ASSERT_NE(live_world, nullptr);
    auto packed_world = MakeRef<PackedScene>();
    ASSERT_TRUE(packed_world->Pack(live_world, PackedScene::PackMode::Authoring));
    Object::Delete(live_world);

    auto assert_save_rejected_and_target_preserved = [&](const std::string& label,
                                                         bool expect_complete) {
        SCOPED_TRACE(label);
        write_text(snapshot_path, hand_bytes_before);
        ASSERT_TRUE(ResourceLoader::Load(
                            snapshot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore)
                            .IsValid());

        std::unordered_set<std::string> refs;
        std::string scan_err;
        const bool complete = PackedScene::CollectReferencedScenePaths(robot_path, &refs, &scan_err);
        EXPECT_EQ(complete, expect_complete) << scan_err;
        if (!expect_complete) {
            EXPECT_FALSE(scan_err.empty());
        }
        EXPECT_TRUE(refs.contains(ResolveAbsoluteResourcePath(robot_path)));
        EXPECT_TRUE(refs.contains(ResolveAbsoluteResourcePath(sibling_path)));

        std::string cycle_chain;
        EXPECT_TRUE(PackedScene::HasSceneDependencyCycleForSaveTarget(
                snapshot_path, packed_world, &cycle_chain));
        EXPECT_FALSE(cycle_chain.empty());

        EXPECT_FALSE(ResourceSaver::Save(packed_world, snapshot_path));
        EXPECT_EQ(read_bytes(snapshot_path), hand_bytes_before);
        EXPECT_TRUE(ResourceLoader::Load(
                            snapshot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore)
                            .IsValid());
    };

    // 1. Missing dependency explicitly referenced by on-disk Robot.jscn (Hand moved away).
    std::filesystem::rename(
            project_settings.GlobalizePath(hand_path), base_dir / "Hand_moved.jscn", ec);
    ASSERT_FALSE(ec);
    assert_save_rejected_and_target_preserved("missing_on_disk_dependency", false);

    // 2. Broken symlink at Hand.jscn.
    std::filesystem::create_symlink(
            "nonexistent_target.jscn", project_settings.GlobalizePath(hand_path), ec);
    ASSERT_FALSE(ec);
    assert_save_rejected_and_target_preserved("broken_symlink_dependency", false);
    std::filesystem::remove(project_settings.GlobalizePath(hand_path), ec);

    // 3. Existing normal dependency cycle NOT involving snapshot_path (Robot -> Hand -> Robot).
    {
        std::string cyclic_hand = robot_bytes_before;
        const std::size_t pos = cyclic_hand.find(hand_path);
        ASSERT_NE(pos, std::string::npos);
        cyclic_hand.replace(pos, hand_path.size(), robot_path);
        write_text(hand_path, cyclic_hand);
    }
    assert_save_rejected_and_target_preserved("existing_normal_cycle", false);

    // 4. Malformed __EXT_RESOURCES__ entries matching Loader checks: [null], missing __ID__,
    //    duplicate __ID__, empty __PATH__, and unsupported future __VERSION__.
    {
        std::string null_entry = hand_bytes_before;
        const std::size_t bracket =
                null_entry.find('[', null_entry.find("__EXT_RESOURCES__"));
        ASSERT_NE(bracket, std::string::npos);
        null_entry.insert(bracket + 1, "null");
        write_text(hand_path, null_entry);
        assert_save_rejected_and_target_preserved("malformed_ext_null", false);
    }
    {
        Json missing_id = Json::parse(hand_bytes_before);
        missing_id["__EXT_RESOURCES__"] = Json::array({
                {{"__TYPE__", "PackedScene"}, {"__PATH__", sibling_path}}
        });
        write_text(hand_path, missing_id.dump(2));
        assert_save_rejected_and_target_preserved("malformed_ext_missing_id", false);
    }
    {
        Json dup_id = Json::parse(hand_bytes_before);
        dup_id["__EXT_RESOURCES__"] = Json::array({
                {{"__ID__", "1"}, {"__TYPE__", "PackedScene"}, {"__PATH__", sibling_path}},
                {{"__ID__", "1"}, {"__TYPE__", "PackedScene"}, {"__PATH__", sibling_path}}
        });
        write_text(hand_path, dup_id.dump(2));
        assert_save_rejected_and_target_preserved("malformed_ext_duplicate_id", false);
    }
    {
        Json empty_path = Json::parse(hand_bytes_before);
        empty_path["__EXT_RESOURCES__"] = Json::array({
                {{"__ID__", "1"}, {"__TYPE__", "PackedScene"}, {"__PATH__", ""}}
        });
        write_text(hand_path, empty_path.dump(2));
        assert_save_rejected_and_target_preserved("malformed_ext_empty_path", false);
    }
    {
        Json future_ver = Json::parse(hand_bytes_before);
        future_ver["__VERSION__"] = kSceneDocumentCurrentVersion + 1;
        write_text(hand_path, future_ver.dump(2));
        assert_save_rejected_and_target_preserved("unsupported_future_version", false);
    }

    // 5. Restore Hand.jscn and verify shared diamond DAG (World -> {Left, Right} -> Shared)
    //    is deduplicated cleanly with zero false-positive cycle reports.
    write_text(hand_path, hand_bytes_before);
    {
        const std::string shared_leaf = "res://p22_8_dep_validation/SharedLeaf.jscn";
        const std::string left_branch = "res://p22_8_dep_validation/LeftBranch.jscn";
        const std::string right_branch = "res://p22_8_dep_validation/RightBranch.jscn";
        const std::string diamond_world = "res://p22_8_dep_validation/DiamondWorld.jscn";
        save_simple_scene(shared_leaf, "SharedLeaf", {});
        save_simple_scene(left_branch, "Left", {shared_leaf});
        save_simple_scene(right_branch, "Right", {shared_leaf});
        save_simple_scene(diamond_world, "DiamondWorld", {left_branch, right_branch});

        std::unordered_set<std::string> diamond_refs;
        std::string diamond_err;
        EXPECT_TRUE(PackedScene::CollectReferencedScenePaths(
                diamond_world, &diamond_refs, &diamond_err))
                << diamond_err;
        EXPECT_TRUE(diamond_err.empty());
        EXPECT_TRUE(diamond_refs.contains(ResolveAbsoluteResourcePath(shared_leaf)));
        EXPECT_TRUE(diamond_refs.contains(ResolveAbsoluteResourcePath(left_branch)));
        EXPECT_TRUE(diamond_refs.contains(ResolveAbsoluteResourcePath(right_branch)));

        Ref<PackedScene> loaded_diamond = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(
                        diamond_world, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(loaded_diamond.IsValid());
        std::string cycle_chain;
        EXPECT_FALSE(PackedScene::HasSceneDependencyCycleForSaveTarget(
                snapshot_path, loaded_diamond, &cycle_chain))
                << cycle_chain;
        EXPECT_TRUE(ResourceSaver::Save(loaded_diamond, snapshot_path));
        EXPECT_TRUE(ResourceLoader::Load(
                            snapshot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore)
                            .IsValid());
    }

    // 6. Unsaved in-memory PackedScene (path not yet on disk) remains valid for cycle queries
    //    and dependency scans, while still catching an in-memory cycle.
    {
        auto* unsaved_root = Object::New<Node3D>();
        unsaved_root->SetName("Unsaved");
        auto unsaved_scene = MakeRef<PackedScene>();
        ASSERT_TRUE(unsaved_scene->Pack(unsaved_root));
        Object::Delete(unsaved_root);
        unsaved_scene->SetPathWithoutCache("res://p22_8_dep_validation/NeverSaved.jscn");

        std::unordered_set<std::string> unsaved_refs;
        std::string unsaved_err;
        EXPECT_TRUE(PackedScene::CollectReferencedScenePaths(
                unsaved_scene, &unsaved_refs, &unsaved_err))
                << unsaved_err;
        EXPECT_FALSE(PackedScene::WouldCreateSceneDependencyCycle(
                snapshot_path, unsaved_scene, nullptr));
        EXPECT_TRUE(PackedScene::WouldCreateSceneDependencyCycle(
                "res://p22_8_dep_validation/NeverSaved.jscn", unsaved_scene, nullptr));
    }
}

TEST_F(TestResourceFormatScene,
       p22_9_save_and_dependency_scan_reject_missing_direct_deps_and_unresolved_instance_refs) {
    using namespace gobot;

    const std::filesystem::path root_dir(project_settings.GetProjectPath());
    const std::filesystem::path base_dir = root_dir / "p22_9_direct_and_ref_validation";
    std::error_code ec;
    std::filesystem::remove_all(base_dir, ec);
    std::filesystem::create_directories(base_dir / "sub", ec);
    ASSERT_FALSE(ec);
    struct ScopedDirCleanup {
        std::filesystem::path dir;
        ~ScopedDirCleanup() {
            std::error_code cleanup_ec;
            std::filesystem::remove_all(dir, cleanup_ec);
        }
    } cleanup{base_dir};

    auto read_bytes = [&](const std::string& res_path) -> std::string {
        std::ifstream in(project_settings.GlobalizePath(res_path), std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    };
    auto write_text = [&](const std::string& res_path, const std::string& content) {
        const std::filesystem::path disk_path(project_settings.GlobalizePath(res_path));
        std::filesystem::create_directories(disk_path.parent_path(), ec);
        std::ofstream out(disk_path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open()) << disk_path;
        out << content;
        ASSERT_TRUE(out.good());
    };
    auto save_simple_scene = [&](const std::string& res_path,
                                 const std::string& root_name,
                                 const std::vector<std::string>& child_scene_paths) {
        auto* root = Object::New<Node3D>();
        root->SetName(root_name);
        for (std::size_t i = 0; i < child_scene_paths.size(); ++i) {
            Ref<PackedScene> child_asset = dynamic_pointer_cast<PackedScene>(
                    ResourceLoader::Load(
                            child_scene_paths[i], "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
            ASSERT_TRUE(child_asset.IsValid()) << child_scene_paths[i];
            child_asset->SetPathWithoutCache(child_scene_paths[i]);
            Node* inst = child_asset->Instantiate();
            ASSERT_NE(inst, nullptr);
            inst->SetName(i == 0 ? "Hand" : ("Child_" + std::to_string(i)));
            inst->SetSceneInstance(child_asset);
            root->AddChild(inst);
        }
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(root));
        ASSERT_TRUE(ResourceSaver::Save(packed, res_path));
        Object::Delete(root);
    };

    const std::string hand_path = "res://p22_9_direct_and_ref_validation/Hand.jscn";
    const std::string robot_path = "res://p22_9_direct_and_ref_validation/sub/Robot.jscn";
    const std::string world_path = "res://p22_9_direct_and_ref_validation/World.jscn";
    const std::string snapshot_path = "res://p22_9_direct_and_ref_validation/Snapshot.jscn";
    const std::string ext_mat_path = "res://p22_9_direct_and_ref_validation/ExtMat.jres";
    const std::string target_jres_path = "res://p22_9_direct_and_ref_validation/TargetMesh.jres";

    save_simple_scene(hand_path, "Hand", {});
    save_simple_scene(robot_path, "Robot", {hand_path});
    save_simple_scene(world_path, "World", {robot_path});

    auto ext_mat = MakeRef<PBRMaterial3D>();
    ext_mat->SetRoughness(0.35f);
    ext_mat->SetPathWithoutCache(ext_mat_path);
    ASSERT_TRUE(ResourceSaver::Save(ext_mat, ext_mat_path));

    auto target_mesh_baseline = MakeRef<BoxMesh>();
    ASSERT_TRUE(ResourceSaver::Save(target_mesh_baseline, target_jres_path));
    const std::string target_jres_bytes_before = read_bytes(target_jres_path);

    const std::string hand_bytes_before = read_bytes(hand_path);
    const std::string robot_bytes_before = read_bytes(robot_path);

    // Pack World -> Robot -> Hand in memory while all assets are healthy.
    Ref<PackedScene> loaded_world = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(loaded_world.IsValid());
    Node* live_world = loaded_world->Instantiate();
    ASSERT_NE(live_world, nullptr);
    auto packed_world = MakeRef<PackedScene>();
    ASSERT_TRUE(packed_world->Pack(live_world, PackedScene::PackMode::Authoring));
    Object::Delete(live_world);

    auto assert_world_save_rejected = [&](const std::string& label, bool expect_robot_scan_complete) {
        SCOPED_TRACE(label);
        write_text(snapshot_path, hand_bytes_before);
        ASSERT_TRUE(ResourceLoader::Load(
                            snapshot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore)
                            .IsValid());

        std::unordered_set<std::string> refs;
        std::string scan_err;
        const bool complete = PackedScene::CollectReferencedScenePaths(robot_path, &refs, &scan_err);
        EXPECT_EQ(complete, expect_robot_scan_complete) << scan_err;
        if (!expect_robot_scan_complete) {
            EXPECT_FALSE(scan_err.empty());
        }

        std::string cycle_chain;
        EXPECT_TRUE(PackedScene::HasSceneDependencyCycleForSaveTarget(
                snapshot_path, packed_world, &cycle_chain));
        EXPECT_FALSE(cycle_chain.empty());

        EXPECT_FALSE(ResourceSaver::Save(packed_world, snapshot_path));
        EXPECT_EQ(read_bytes(snapshot_path), hand_bytes_before);
        EXPECT_TRUE(ResourceLoader::Load(
                            snapshot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore)
                            .IsValid());
    };

    // 1. Direct referenced scene file (Robot.jscn) moved away from disk -> save MUST fail and preserve target.
    std::filesystem::rename(
            project_settings.GlobalizePath(robot_path), base_dir / "MovedRobot.jscn", ec);
    ASSERT_FALSE(ec);
    EXPECT_TRUE(PackedScene::WouldDependencyPathCreateSceneCycle(snapshot_path, robot_path));
    EXPECT_FALSE(PackedScene::WouldDependencyPathCreateSceneCycle(
            snapshot_path, robot_path, nullptr, false));
    assert_world_save_rejected("direct_missing_plain_scene", true);

    std::filesystem::rename(
            base_dir / "MovedRobot.jscn", project_settings.GlobalizePath(robot_path), ec);
    ASSERT_FALSE(ec);

    // 2. Direct referenced scene symlink moved away while its physical target still exists -> save MUST fail.
    const std::string link_robot_path = "res://p22_9_direct_and_ref_validation/LinkRobot.jscn";
    std::filesystem::create_symlink(
            "sub/Robot.jscn", project_settings.GlobalizePath(link_robot_path), ec);
    if (!ec) {
        Ref<PackedScene> link_robot = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(
                        link_robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(link_robot.IsValid());
        link_robot->SetPathWithoutCache(link_robot_path);

        auto* link_world = Object::New<Node3D>();
        link_world->SetName("LinkWorld");
        Node* inst = link_robot->Instantiate();
        ASSERT_NE(inst, nullptr);
        inst->SetSceneInstance(link_robot);
        link_world->AddChild(inst);
        auto packed_link_world = MakeRef<PackedScene>();
        ASSERT_TRUE(packed_link_world->Pack(link_world, PackedScene::PackMode::Authoring));
        Object::Delete(link_world);

        std::filesystem::rename(
                project_settings.GlobalizePath(link_robot_path), base_dir / "MovedLinkRobot.jscn", ec);
        ASSERT_FALSE(ec);

        write_text(snapshot_path, hand_bytes_before);
        std::string link_chain;
        EXPECT_TRUE(PackedScene::HasSceneDependencyCycleForSaveTarget(
                snapshot_path, packed_link_world, &link_chain));
        EXPECT_FALSE(link_chain.empty());
        EXPECT_FALSE(ResourceSaver::Save(packed_link_world, snapshot_path));
        EXPECT_EQ(read_bytes(snapshot_path), hand_bytes_before);
        EXPECT_TRUE(ResourceLoader::Load(
                            snapshot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore)
                            .IsValid());
        std::filesystem::remove(base_dir / "MovedLinkRobot.jscn", ec);
    }

    // 3. Direct missing external .jres dependency when saving a .jres resource -> save MUST fail.
    {
        auto mesh_with_ext_mat = MakeRef<BoxMesh>();
        mesh_with_ext_mat->SetMaterial(ext_mat);
        std::filesystem::rename(
                project_settings.GlobalizePath(ext_mat_path), base_dir / "MovedExtMat.jres", ec);
        ASSERT_FALSE(ec);

        EXPECT_FALSE(ResourceSaver::Save(mesh_with_ext_mat, target_jres_path));
        EXPECT_EQ(read_bytes(target_jres_path), target_jres_bytes_before);
        EXPECT_TRUE(ResourceLoader::Load(
                            target_jres_path, "BoxMesh", ResourceFormatLoader::CacheMode::Ignore)
                            .IsValid());

        std::filesystem::rename(
                base_dir / "MovedExtMat.jres", project_settings.GlobalizePath(ext_mat_path), ec);
        ASSERT_FALSE(ec);
        EXPECT_TRUE(ResourceSaver::Save(mesh_with_ext_mat, target_jres_path));
        EXPECT_TRUE(ResourceLoader::Load(
                            target_jres_path, "BoxMesh", ResourceFormatLoader::CacheMode::Ignore)
                            .IsValid());
    }

    // 4. Unresolved instance ExtResource ID in Robot.jscn (exact mismatch between __EXT_RESOURCES__ and __NODES__).
    {
        Json wrong_id = Json::parse(robot_bytes_before);
        ASSERT_TRUE(wrong_id["__EXT_RESOURCES__"].is_array());
        ASSERT_FALSE(wrong_id["__EXT_RESOURCES__"].empty());
        wrong_id["__EXT_RESOURCES__"][0]["__ID__"] =
                "changed_" + wrong_id["__EXT_RESOURCES__"][0]["__ID__"].get<std::string>();
        write_text(robot_path, wrong_id.dump(2));
        assert_world_save_rejected("unresolved_ext_resource_instance_id", false);
    }

    // 5. Malformed instance reference strings / non-string / SubResource mismatch / RESOURCE target / v5 instance+properties.
    {
        Json empty_id = Json::parse(robot_bytes_before);
        empty_id["__NODES__"][1]["instance"] = "ExtResource()";
        write_text(robot_path, empty_id.dump(2));
        assert_world_save_rejected("malformed_empty_ext_resource_id", false);
    }
    {
        Json trailing = Json::parse(robot_bytes_before);
        trailing["__NODES__"][1]["instance"] =
                trailing["__NODES__"][1]["instance"].get<std::string>() + "trailing";
        write_text(robot_path, trailing.dump(2));
        assert_world_save_rejected("malformed_trailing_ext_resource_ref", false);
    }
    {
        Json non_string = Json::parse(robot_bytes_before);
        non_string["__NODES__"][1]["instance"] = 42;
        write_text(robot_path, non_string.dump(2));
        assert_world_save_rejected("malformed_non_string_instance_ref", false);
    }
    {
        Json missing_sub = Json::parse(robot_bytes_before);
        missing_sub["__NODES__"][1]["instance"] = "SubResource(missing_sub)";
        write_text(robot_path, missing_sub.dump(2));
        assert_world_save_rejected("missing_sub_resource_instance_ref", false);
    }
    {
        Json wrong_sub_type = Json::parse(robot_bytes_before);
        wrong_sub_type["__SUB_RESOURCES__"] = Json::array({
                {{"__ID__", "mat_sub"}, {"__TYPE__", "PBRMaterial3D"}}
        });
        wrong_sub_type["__NODES__"][1]["instance"] = "SubResource(mat_sub)";
        write_text(robot_path, wrong_sub_type.dump(2));
        assert_world_save_rejected("non_packed_scene_sub_resource_instance_ref", false);
    }
    {
        Json dup_sub = Json::parse(robot_bytes_before);
        dup_sub["__SUB_RESOURCES__"] = Json::array({
                {{"__ID__", "dup_sub"}, {"__TYPE__", "PBRMaterial3D"}},
                {{"__ID__", "dup_sub"}, {"__TYPE__", "PBRMaterial3D"}}
        });
        write_text(robot_path, dup_sub.dump(2));
        assert_world_save_rejected("duplicate_sub_resource_id", false);
    }
    {
        Json resource_target = Json::parse(robot_bytes_before);
        resource_target["__EXT_RESOURCES__"][0]["__PATH__"] = ext_mat_path;
        resource_target["__EXT_RESOURCES__"][0]["__TYPE__"] = "PBRMaterial3D";
        write_text(robot_path, resource_target.dump(2));
        assert_world_save_rejected("instance_pointing_to_jres_resource", false);
    }
    {
        Json instance_with_props = Json::parse(robot_bytes_before);
        instance_with_props["__NODES__"][1]["properties"] = Json::object();
        write_text(robot_path, instance_with_props.dump(2));
        assert_world_save_rejected("v5_instance_node_with_properties", false);
    }
    {
        // Unresolved Ref<Resource> property on a regular node and on a sub-resource MUST be rejected,
        // while a plain string property containing "ExtResource(...)" MUST remain valid.
        Json bad_node_prop = Json::parse(robot_bytes_before);
        bad_node_prop["__NODES__"].push_back({
                {"type", "MeshInstance3D"},
                {"name", "BadMesh"},
                {"parent", 0},
                {"properties", {{"material", "ExtResource(missing_mat_id)"}}}
        });
        write_text(robot_path, bad_node_prop.dump(2));
        assert_world_save_rejected("unresolved_node_ref_property_ext_id", false);

        Json bad_sub_prop = Json::parse(robot_bytes_before);
        bad_sub_prop["__SUB_RESOURCES__"] = Json::array({
                {{"__ID__", "box_1"}, {"__TYPE__", "BoxMesh"}, {"material", "SubResource(missing_sub_mat)"}}
        });
        write_text(robot_path, bad_sub_prop.dump(2));
        assert_world_save_rejected("unresolved_sub_resource_ref_property_id", false);

        Json literal_string_prop = Json::parse(robot_bytes_before);
        literal_string_prop["__NODES__"][0]["properties"]["semantic_label"] =
                "ExtResource(literal_string_label)";
        write_text(robot_path, literal_string_prop.dump(2));
        std::unordered_set<std::string> str_refs;
        std::string str_err;
        EXPECT_TRUE(PackedScene::CollectReferencedScenePaths(robot_path, &str_refs, &str_err))
                << str_err;
        EXPECT_TRUE(ResourceSaver::Save(packed_world, snapshot_path));
        EXPECT_TRUE(ResourceLoader::Load(
                            snapshot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore)
                            .IsValid());
    }

    // 6. Restoring valid Robot.jscn succeeds and preserves unsaved in-memory root queries.
    write_text(robot_path, robot_bytes_before);
    {
        std::unordered_set<std::string> refs;
        std::string scan_err;
        EXPECT_TRUE(PackedScene::CollectReferencedScenePaths(robot_path, &refs, &scan_err)) << scan_err;
        EXPECT_TRUE(ResourceSaver::Save(packed_world, snapshot_path));
        EXPECT_TRUE(ResourceLoader::Load(
                            snapshot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore)
                            .IsValid());

        auto* unsaved_root = Object::New<Node3D>();
        unsaved_root->SetName("UnsavedRoot");
        auto unsaved_scene = MakeRef<PackedScene>();
        ASSERT_TRUE(unsaved_scene->Pack(unsaved_root));
        Object::Delete(unsaved_root);
        unsaved_scene->SetPathWithoutCache("res://p22_9_direct_and_ref_validation/NeverSaved.jscn");

        std::unordered_set<std::string> unsaved_refs;
        std::string unsaved_err;
        EXPECT_TRUE(PackedScene::CollectReferencedScenePaths(
                unsaved_scene, &unsaved_refs, &unsaved_err))
                << unsaved_err;
        EXPECT_FALSE(PackedScene::WouldCreateSceneDependencyCycle(snapshot_path, unsaved_scene));
        EXPECT_TRUE(PackedScene::WouldCreateSceneDependencyCycle(
                "res://p22_9_direct_and_ref_validation/NeverSaved.jscn", unsaved_scene));
    }
}

TEST_F(TestResourceFormatScene,
       p22_10_unified_document_validation_rejects_ref_type_mismatches_and_bad_structure) {
    using namespace gobot;

    const std::string dir = "res://p22_10_unified_validation";
    const std::filesystem::path global_dir = project_settings.GlobalizePath(dir);
    {
        std::error_code pre_ec;
        std::filesystem::remove_all(global_dir, pre_ec);
    }
    struct DirCleanupGuard {
        std::filesystem::path path;
        ~DirCleanupGuard() {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    } dir_cleanup{global_dir};
    const std::string hand_path = dir + "/Hand.jscn";
    const std::string robot_path = dir + "/sub/Robot.jscn";
    const std::string snapshot_path = dir + "/Snapshot.jscn";
    const std::string mat_path = dir + "/material.jres";
    const std::string box_path = dir + "/box.jres";
    const std::string target_jres_path = dir + "/target.jres";

    auto read_bytes = [&](const std::string& res_path) -> std::string {
        std::ifstream in(project_settings.GlobalizePath(res_path), std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    };
    auto write_text = [&](const std::string& res_path, const std::string& text) {
        const std::string global = project_settings.GlobalizePath(res_path);
        std::error_code dir_ec;
        std::filesystem::create_directories(std::filesystem::path(global).parent_path(), dir_ec);
        std::ofstream out(global, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open()) << global;
        out << text;
        ASSERT_TRUE(out.good());
    };

    // Build Hand.jscn -> Robot.jscn -> World in memory.
    {
        auto* hand = Object::New<Node3D>();
        hand->SetName("Hand");
        auto packed_hand = MakeRef<PackedScene>();
        ASSERT_TRUE(packed_hand->Pack(hand));
        Object::Delete(hand);
        ASSERT_TRUE(ResourceSaver::Save(packed_hand, hand_path));
    }
    {
        Ref<PackedScene> hand_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(hand_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(hand_asset.IsValid());
        hand_asset->SetPathWithoutCache(hand_path);
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        Node* hand_inst = hand_asset->Instantiate();
        ASSERT_NE(hand_inst, nullptr);
        hand_inst->SetSceneInstance(hand_asset);
        robot->AddChild(hand_inst);
        auto packed_robot = MakeRef<PackedScene>();
        ASSERT_TRUE(packed_robot->Pack(robot));
        Object::Delete(robot);
        ASSERT_TRUE(ResourceSaver::Save(packed_robot, robot_path));
    }

    Ref<PackedScene> packed_world = MakeRef<PackedScene>();
    {
        Ref<PackedScene> robot_asset = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(robot_asset.IsValid());
        robot_asset->SetPathWithoutCache(robot_path);
        auto* world = Object::New<Node3D>();
        world->SetName("World");
        Node* robot_inst = robot_asset->Instantiate();
        ASSERT_NE(robot_inst, nullptr);
        robot_inst->SetSceneInstance(robot_asset);
        world->AddChild(robot_inst);
        ASSERT_TRUE(packed_world->Pack(world));
        Object::Delete(world);
    }

    const std::string hand_bytes = read_bytes(hand_path);
    const std::string robot_bytes = read_bytes(robot_path);
    ASSERT_FALSE(hand_bytes.empty());
    ASSERT_FALSE(robot_bytes.empty());

    auto assert_world_save_rejected = [&](const std::string& label) {
        SCOPED_TRACE(label);
        write_text(snapshot_path, hand_bytes);
        ASSERT_TRUE(ResourceLoader::Load(
                            snapshot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore)
                            .IsValid());

        std::unordered_set<std::string> refs;
        std::string scan_err;
        EXPECT_FALSE(PackedScene::CollectReferencedScenePaths(robot_path, &refs, &scan_err))
                << label;
        EXPECT_FALSE(scan_err.empty()) << label;

        EXPECT_FALSE(ResourceSaver::Save(packed_world, snapshot_path)) << label;
        EXPECT_EQ(read_bytes(snapshot_path), hand_bytes) << label;
        EXPECT_TRUE(ResourceLoader::Load(
                            snapshot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore)
                            .IsValid())
                << label;
    };

    // 1. Direct external .jres replaced with incompatible resource type (BoxMesh instead of Material).
    {
        auto mat = MakeRef<PBRMaterial3D>();
        mat->SetPathWithoutCache(mat_path);
        ASSERT_TRUE(ResourceSaver::Save(mat, mat_path));

        auto box = MakeRef<BoxMesh>();
        ASSERT_TRUE(ResourceSaver::Save(box, target_jres_path));
        ASSERT_TRUE(ResourceLoader::Load(
                            target_jres_path, "BoxMesh", ResourceFormatLoader::CacheMode::Ignore)
                            .IsValid());
        const std::string target_bytes_before = read_bytes(target_jres_path);

        // Overwrite material.jres with a valid BoxMesh.jres; saving BoxMesh referencing it MUST fail.
        ASSERT_TRUE(ResourceSaver::Save(MakeRef<BoxMesh>(), mat_path));
        box->SetMaterial(mat);
        EXPECT_FALSE(ResourceSaver::Save(box, target_jres_path));
        EXPECT_EQ(read_bytes(target_jres_path), target_bytes_before);
        auto reloaded_box = dynamic_pointer_cast<BoxMesh>(ResourceLoader::Load(
                target_jres_path, "BoxMesh", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(reloaded_box.IsValid());
        EXPECT_FALSE(reloaded_box->GetMaterial().IsValid());

        // Same when referenced via a scene MeshInstance3D's built-in sub-resource BoxMesh with ReplaceSubResourcePaths:
        // failed save must also leave sub-resource identity untouched.
        auto sub_box = MakeRef<BoxMesh>();
        sub_box->SetMaterial(mat);
        const std::string sub_id_before = sub_box->GetUniqueId();
        const std::string sub_path_before = sub_box->GetPath();
        auto* mesh_root = Object::New<MeshInstance3D>();
        mesh_root->SetName("MeshRoot");
        mesh_root->SetMesh(sub_box);
        auto mesh_scene = MakeRef<PackedScene>();
        ASSERT_TRUE(mesh_scene->Pack(mesh_root));
        Object::Delete(mesh_root);

        write_text(snapshot_path, hand_bytes);
        EXPECT_FALSE(ResourceSaver::Save(
                mesh_scene, snapshot_path, ResourceSaverFlags::ReplaceSubResourcePaths));
        EXPECT_EQ(read_bytes(snapshot_path), hand_bytes);
        EXPECT_EQ(sub_box->GetUniqueId(), sub_id_before);
        EXPECT_EQ(sub_box->GetPath(), sub_path_before);

        // Restoring a compatible Material allows saving both .jres and .jscn cleanly.
        ASSERT_TRUE(ResourceSaver::Save(MakeRef<PBRMaterial3D>(), mat_path));
        EXPECT_TRUE(ResourceSaver::Save(box, target_jres_path));
        EXPECT_TRUE(ResourceLoader::Load(
                            target_jres_path, "BoxMesh", ResourceFormatLoader::CacheMode::Ignore)
                            .IsValid());
        EXPECT_TRUE(ResourceSaver::Save(mesh_scene, snapshot_path));
        EXPECT_TRUE(ResourceLoader::Load(
                            snapshot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore)
                            .IsValid());
    }

    // 2. Transitive .jres type mismatch (Robot.jscn -> box.jres -> material.jres replaced with SphereShape3D).
    {
        auto mat = MakeRef<PBRMaterial3D>();
        mat->SetPathWithoutCache(mat_path);
        ASSERT_TRUE(ResourceSaver::Save(mat, mat_path));
        auto box = MakeRef<BoxMesh>();
        box->SetMaterial(mat);
        ASSERT_TRUE(ResourceSaver::Save(box, box_path));

        Json doc = Json::parse(robot_bytes);
        doc["__EXT_RESOURCES__"].push_back({
                {"__ID__", "box_ext"},
                {"__TYPE__", "BoxMesh"},
                {"__PATH__", box_path}
        });
        doc["__NODES__"].push_back({
                {"type", "MeshInstance3D"},
                {"name", "Visual"},
                {"parent", 0},
                {"properties", {{"mesh", "ExtResource(box_ext)"}}}
        });
        write_text(robot_path, doc.dump(2));

        // Healthy chain succeeds.
        EXPECT_TRUE(ResourceSaver::Save(packed_world, snapshot_path));
        EXPECT_TRUE(ResourceLoader::Load(
                            snapshot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore)
                            .IsValid());

        // Replace leaf material.jres with CylinderShape3D -> transitive type mismatch MUST be rejected.
        ASSERT_TRUE(ResourceSaver::Save(MakeRef<CylinderShape3D>(), mat_path));
        assert_world_save_rejected("transitive_jres_material_replaced_with_shape");
        ASSERT_TRUE(ResourceSaver::Save(MakeRef<PBRMaterial3D>(), mat_path));
    }

    // 3. External PackedScene ID referenced by a Material property (both shared with instance and standalone).
    {
        Json doc = Json::parse(robot_bytes);
        doc["__NODES__"].push_back({
                {"type", "MeshInstance3D"},
                {"parent", 0},
                {"name", "Mesh"},
                {"properties", {{"material", doc["__NODES__"][1]["instance"]}}}
        });
        write_text(robot_path, doc.dump(2));
        assert_world_save_rejected("shared_ext_packed_scene_referenced_as_material");
    }
    {
        // Even without any instance node and with a misleading __TYPE__="PBRMaterial3D" in __EXT_RESOURCES__,
        // the on-disk target Hand.jscn is a PackedScene and MUST be rejected for MeshInstance3D.material.
        Json doc = {
                {"__VERSION__", kSceneDocumentCurrentVersion},
                {"__META_TYPE__", "SCENE"},
                {"__TYPE__", "PackedScene"},
                {"__EXT_RESOURCES__", {{
                        {"__ID__", "lying_mat"},
                        {"__TYPE__", "PBRMaterial3D"},
                        {"__PATH__", hand_path}
                }}},
                {"__NODES__", {
                        {{"type", "Node3D"}, {"name", "Robot"}, {"parent", -1}},
                        {{"type", "MeshInstance3D"},
                         {"name", "Mesh"},
                         {"parent", 0},
                         {"properties", {{"material", "ExtResource(lying_mat)"}}}}
                }}
        };
        write_text(robot_path, doc.dump(2));
        assert_world_save_rejected("standalone_ext_packed_scene_referenced_as_material");
    }

    // 4. Sub-resource type mismatch and diamond cache hit with stricter required_types.
    {
        Json doc = Json::parse(robot_bytes);
        doc["__SUB_RESOURCES__"] = Json::array({
                {{"__ID__", "shape_sub"}, {"__TYPE__", "CylinderShape3D"}}
        });
        doc["__NODES__"].push_back({
                {"type", "MeshInstance3D"},
                {"parent", 0},
                {"name", "BadSubMatMesh"},
                {"properties", {{"material", "SubResource(shape_sub)"}}}
        });
        write_text(robot_path, doc.dump(2));
        assert_world_save_rejected("sub_resource_shape_referenced_as_material");
    }
    {
        // Diamond DAG: Hand.jscn references box.jres as Mesh (valid, populates completed cache),
        // then Robot.jscn references the same box.jres as Material (incompatible on cache hit).
        Json hand_with_box = {
                {"__VERSION__", kSceneDocumentCurrentVersion},
                {"__META_TYPE__", "SCENE"},
                {"__TYPE__", "PackedScene"},
                {"__EXT_RESOURCES__", {{
                        {"__ID__", "box_ref"},
                        {"__TYPE__", "BoxMesh"},
                        {"__PATH__", box_path}
                }}},
                {"__NODES__", {
                        {{"type", "MeshInstance3D"},
                         {"name", "Hand"},
                         {"parent", -1},
                         {"properties", {{"mesh", "ExtResource(box_ref)"}}}}
                }}
        };
        write_text(hand_path, hand_with_box.dump(2));

        Json robot_diamond = Json::parse(robot_bytes);
        robot_diamond["__EXT_RESOURCES__"].push_back({
                {"__ID__", "box_as_mat"},
                {"__TYPE__", "PBRMaterial3D"},
                {"__PATH__", box_path}
        });
        robot_diamond["__NODES__"].push_back({
                {"type", "MeshInstance3D"},
                {"name", "DiamondMesh"},
                {"parent", 0},
                {"properties", {{"material", "ExtResource(box_as_mat)"}}}
        });
        write_text(robot_path, robot_diamond.dump(2));
        assert_world_save_rejected("diamond_cache_hit_rejects_incompatible_required_type");
        write_text(hand_path, hand_bytes);
    }

    // 5. Shared structural validation (parent index, hierarchy cycles/roots, parent_subpath, node/sub types, MatrixData).
    {
        Json bad_parent = Json::parse(robot_bytes);
        bad_parent["__NODES__"][1]["parent"] = 999;
        write_text(robot_path, bad_parent.dump(2));
        assert_world_save_rejected("parent_index_out_of_range");
    }
    {
        Json overflow_parent = Json::parse(robot_bytes);
        overflow_parent["__NODES__"][1]["parent"] = std::uint64_t{4294967296ULL};
        write_text(robot_path, overflow_parent.dump(2));
        assert_world_save_rejected("parent_index_uint64_overflow");
    }
    {
        Json parent_cycle = Json::parse(robot_bytes);
        parent_cycle["__NODES__"][0]["parent"] = 1;
        parent_cycle["__NODES__"][1]["parent"] = 0;
        write_text(robot_path, parent_cycle.dump(2));
        assert_world_save_rejected("parent_hierarchy_cycle");
    }
    {
        Json two_roots = Json::parse(robot_bytes);
        two_roots["__NODES__"][1]["parent"] = -1;
        write_text(robot_path, two_roots.dump(2));
        assert_world_save_rejected("multiple_root_nodes");
    }
    {
        Json bad_subpath = Json::parse(robot_bytes);
        bad_subpath["__NODES__"].push_back({
                {"type", "Node3D"},
                {"name", "LocalBad"},
                {"parent", 1},
                {"parent_subpath", "arm/../wrist"}
        });
        write_text(robot_path, bad_subpath.dump(2));
        assert_world_save_rejected("invalid_parent_subpath_dotdot");
    }
    {
        Json missing_subpath = Json::parse(robot_bytes);
        missing_subpath["__NODES__"].push_back({
                {"type", "Node3D"},
                {"name", "LocalMissingSubpath"},
                {"parent", 1}
        });
        write_text(robot_path, missing_subpath.dump(2));
        assert_world_save_rejected("missing_parent_subpath_under_instance");
    }
    {
        Json non_inst_subpath = Json::parse(robot_bytes);
        non_inst_subpath["__NODES__"].push_back({
                {"type", "Node3D"},
                {"name", "BadNonInstanceSubpath"},
                {"parent", 0},
                {"parent_subpath", "."}
        });
        write_text(robot_path, non_inst_subpath.dump(2));
        assert_world_save_rejected("parent_subpath_under_non_instance");
    }
    {
        Json non_node_type = Json::parse(robot_bytes);
        non_node_type["__NODES__"].push_back({
                {"type", "BoxMesh"},
                {"name", "NotANode"},
                {"parent", 0}
        });
        write_text(robot_path, non_node_type.dump(2));
        assert_world_save_rejected("non_node_class_in_nodes");
    }
    {
        Json non_res_sub = Json::parse(robot_bytes);
        non_res_sub["__SUB_RESOURCES__"] = Json::array({
                {{"__ID__", "bad_sub"}, {"__TYPE__", "Node3D"}}
        });
        write_text(robot_path, non_res_sub.dump(2));
        assert_world_save_rejected("non_resource_class_in_sub_resources");
    }
    {
        Json bad_vec_dims = Json::parse(robot_bytes);
        bad_vec_dims["__NODES__"][0]["properties"]["position"] = {
                {"matrix_data", {{"rows", 2}, {"cols", 1}, {"storage", {1.0, 2.0}}}}
        };
        write_text(robot_path, bad_vec_dims.dump(2));
        assert_world_save_rejected("fixed_vector3_wrong_matrix_dimensions");
    }

    // 6. Direct and symlinked .jres self-cycle MUST be rejected without modifying the existing file.
    {
        auto self_box = MakeRef<BoxMesh>();
        ASSERT_TRUE(ResourceSaver::Save(self_box, target_jres_path));
        const std::string target_bytes_before = read_bytes(target_jres_path);

        auto self_mat = MakeRef<PBRMaterial3D>();
        self_mat->SetPathWithoutCache(target_jres_path);
        self_box->SetMaterial(self_mat);
        EXPECT_FALSE(ResourceSaver::Save(self_box, target_jres_path));
        EXPECT_EQ(read_bytes(target_jres_path), target_bytes_before);

        const std::string sym_path = dir + "/sym_to_target.jres";
        std::error_code sym_ec;
        std::filesystem::create_symlink(
                "target.jres", project_settings.GlobalizePath(sym_path), sym_ec);
        ASSERT_FALSE(sym_ec);
        auto sym_mat = MakeRef<PBRMaterial3D>();
        sym_mat->SetPathWithoutCache(sym_path);
        self_box->SetMaterial(sym_mat);
        EXPECT_FALSE(ResourceSaver::Save(self_box, target_jres_path));
        EXPECT_EQ(read_bytes(target_jres_path), target_bytes_before);
    }

    // 7. Restoring clean Robot.jscn succeeds cleanly and instantiates.
    write_text(robot_path, robot_bytes);
    EXPECT_TRUE(ResourceSaver::Save(packed_world, snapshot_path));
    {
        Ref<PackedScene> reloaded = dynamic_pointer_cast<PackedScene>(ResourceLoader::Load(
                snapshot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(reloaded.IsValid());
        Node* instantiated = reloaded->Instantiate();
        ASSERT_NE(instantiated, nullptr);
        EXPECT_NE(instantiated->GetNodeOrNull(NodePath("Robot/Hand")), nullptr);
        Object::Delete(instantiated);
    }
}

TEST_F(TestResourceFormatScene,
       p22_11_readonly_properties_and_embedded_packed_scene_rejected_with_instantiate_checks) {
    using namespace gobot;

    const std::string dir = "res://p22_11_readonly_and_embedded_scene";
    const std::filesystem::path global_dir = project_settings.GlobalizePath(dir);
    {
        std::error_code pre_ec;
        std::filesystem::remove_all(global_dir, pre_ec);
    }
    struct DirCleanupGuard {
        std::filesystem::path path;
        ~DirCleanupGuard() {
            std::error_code cleanup_ec;
            std::filesystem::remove_all(path, cleanup_ec);
        }
    } cleanup_guard{global_dir};

    const std::string hand_path = dir + "/Hand.jscn";
    const std::string robot_path = dir + "/Robot.jscn";
    const std::string snapshot_path = dir + "/Snapshot.jscn";
    const std::string mat_path = dir + "/Mat.jres";
    const std::string target_jres_path = dir + "/TargetMesh.jres";
    const std::string bad_scene_jres_path = dir + "/BadSceneRes.jres";

    auto read_bytes = [&](const std::string& res_path) -> std::string {
        std::ifstream in(project_settings.GlobalizePath(res_path), std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    };
    auto write_text = [&](const std::string& res_path, const std::string& text) {
        const std::filesystem::path p(project_settings.GlobalizePath(res_path));
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open()) << p.string();
        out << text;
    };
    auto expect_scene_loads_and_instantiates = [&](const std::string& res_path,
                                                   const std::string& expected_node_path) {
        Ref<PackedScene> loaded = dynamic_pointer_cast<PackedScene>(ResourceLoader::Load(
                res_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(loaded.IsValid()) << res_path;
        Node* inst = loaded->Instantiate();
        ASSERT_NE(inst, nullptr) << res_path;
        if (!expected_node_path.empty()) {
            EXPECT_NE(inst->GetNodeOrNull(NodePath(expected_node_path)), nullptr)
                    << res_path << " missing " << expected_node_path;
        }
        Object::Delete(inst);
    };

    // Build valid Hand -> Robot -> World chain plus external Material + BoxMesh .jres files.
    {
        auto* hand = Object::New<Node3D>();
        hand->SetName("Hand");
        auto* tip = Object::New<Node3D>();
        tip->SetName("Tip");
        hand->AddChild(tip);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(hand));
        ASSERT_TRUE(ResourceSaver::Save(packed, hand_path));
        Object::Delete(hand);
    }
    {
        Ref<PackedScene> hand_asset = dynamic_pointer_cast<PackedScene>(ResourceLoader::Load(
                hand_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(hand_asset.IsValid());
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        Node* hand_inst = hand_asset->Instantiate();
        ASSERT_NE(hand_inst, nullptr);
        hand_inst->SetSceneInstance(hand_asset);
        robot->AddChild(hand_inst);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
        Object::Delete(robot);
    }

    Ref<PackedScene> packed_world = MakeRef<PackedScene>();
    {
        Ref<PackedScene> robot_asset = dynamic_pointer_cast<PackedScene>(ResourceLoader::Load(
                robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Reuse));
        ASSERT_TRUE(robot_asset.IsValid());
        auto* world = Object::New<Node3D>();
        world->SetName("World");
        Node* robot_inst = robot_asset->Instantiate();
        ASSERT_NE(robot_inst, nullptr);
        robot_inst->SetSceneInstance(robot_asset);
        world->AddChild(robot_inst);
        ASSERT_TRUE(packed_world->Pack(world));
        Object::Delete(world);
    }

    const std::string hand_bytes = read_bytes(hand_path);
    const std::string robot_bytes = read_bytes(robot_path);

    auto assert_world_save_rejected_and_direct_load_rejected = [&](const std::string& label) {
        SCOPED_TRACE(label);
        write_text(snapshot_path, hand_bytes);
        expect_scene_loads_and_instantiates(snapshot_path, "Tip");

        std::unordered_set<std::string> refs;
        std::string err;
        EXPECT_FALSE(PackedScene::CollectReferencedScenePaths(robot_path, &refs, &err));
        EXPECT_FALSE(err.empty());
        EXPECT_FALSE(ResourceLoader::Load(
                             robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore)
                             .IsValid());
        EXPECT_FALSE(ResourceSaver::Save(packed_world, snapshot_path));
        EXPECT_EQ(read_bytes(snapshot_path), hand_bytes);
        expect_scene_loads_and_instantiates(snapshot_path, "Tip");
    };

    // 1. Read-only properties on scene nodes MUST be rejected uniformly (wrong type, matching type, null).
    {
        Json doc = Json::parse(robot_bytes);
        doc["__NODES__"][0]["properties"]["child_count"] = "one";
        write_text(robot_path, doc.dump(2));
        assert_world_save_rejected_and_direct_load_rejected("node_readonly_wrong_type");
    }
    {
        Json doc = Json::parse(robot_bytes);
        doc["__NODES__"][0]["properties"]["child_count"] = 0;
        write_text(robot_path, doc.dump(2));
        assert_world_save_rejected_and_direct_load_rejected("node_readonly_matching_type");
    }
    {
        Json doc = Json::parse(robot_bytes);
        doc["__NODES__"][0]["properties"]["child_count"] = nullptr;
        write_text(robot_path, doc.dump(2));
        assert_world_save_rejected_and_direct_load_rejected("node_readonly_null");
    }
    {
        Json doc = Json::parse(robot_bytes);
        doc["__NODES__"][0]["properties"]["inside_tree"] = true;
        write_text(robot_path, doc.dump(2));
        assert_world_save_rejected_and_direct_load_rejected("node_readonly_inside_tree");
    }

    // 2. Read-only properties on sub-resources MUST be rejected uniformly (matching type and wrong type).
    {
        Json doc = Json::parse(robot_bytes);
        doc["__SUB_RESOURCES__"] = Json::array({
                {{"__TYPE__", "BoxMesh"}, {"__ID__", "box_ro"}, {"use_count", 1}}
        });
        write_text(robot_path, doc.dump(2));
        assert_world_save_rejected_and_direct_load_rejected("sub_resource_readonly_matching_type");
    }
    {
        Json doc = Json::parse(robot_bytes);
        doc["__SUB_RESOURCES__"] = Json::array({
                {{"__TYPE__", "BoxMesh"}, {"__ID__", "box_ro_bad"}, {"use_count", "one"}}
        });
        write_text(robot_path, doc.dump(2));
        assert_world_save_rejected_and_direct_load_rejected("sub_resource_readonly_wrong_type");
    }

    // 3. Read-only properties on main __RESOURCE__ documents MUST be rejected on direct load and dependent save.
    {
        auto mat = MakeRef<PBRMaterial3D>();
        mat->SetPathWithoutCache(mat_path);
        ASSERT_TRUE(ResourceSaver::Save(mat, mat_path));
        const std::string mat_bytes_clean = read_bytes(mat_path);

        auto box = MakeRef<BoxMesh>();
        ASSERT_TRUE(ResourceSaver::Save(box, target_jres_path));
        const std::string target_jres_before = read_bytes(target_jres_path);
        ASSERT_TRUE(ResourceLoader::Load(
                            target_jres_path, "BoxMesh", ResourceFormatLoader::CacheMode::Ignore)
                            .IsValid());

        Json bad_mat = Json::parse(mat_bytes_clean);
        bad_mat["__RESOURCE__"]["use_count"] = 1;
        write_text(mat_path, bad_mat.dump(2));

        EXPECT_FALSE(ResourceLoader::Load(
                             mat_path, "PBRMaterial3D", ResourceFormatLoader::CacheMode::Ignore)
                             .IsValid());
        box->SetMaterial(mat);
        EXPECT_FALSE(ResourceSaver::Save(box, target_jres_path));
        EXPECT_EQ(read_bytes(target_jres_path), target_jres_before);
        EXPECT_TRUE(ResourceLoader::Load(
                            target_jres_path, "BoxMesh", ResourceFormatLoader::CacheMode::Ignore)
                            .IsValid());

        write_text(mat_path, mat_bytes_clean);
        EXPECT_TRUE(ResourceSaver::Save(box, target_jres_path));
        Ref<BoxMesh> reloaded_box = dynamic_pointer_cast<BoxMesh>(ResourceLoader::Load(
                target_jres_path, "BoxMesh", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(reloaded_box.IsValid());
        EXPECT_TRUE(reloaded_box->GetMaterial().IsValid());
    }

    // 4. Embedded SubResource PackedScene instances and RESOURCE-kind PackedScene documents MUST be rejected.
    {
        Json doc = Json::parse(robot_bytes);
        doc["__SUB_RESOURCES__"] = Json::array({
                {{"__TYPE__", "PackedScene"}, {"__ID__", "empty"}}
        });
        doc["__NODES__"][1]["instance"] = "SubResource(empty)";
        write_text(robot_path, doc.dump(2));
        assert_world_save_rejected_and_direct_load_rejected("empty_sub_resource_packed_scene_instance");
    }
    {
        Json doc = Json::parse(robot_bytes);
        doc["__SUB_RESOURCES__"] = Json::array({
                {{"__TYPE__", "PackedScene"}, {"__ID__", "unused_empty"}}
        });
        write_text(robot_path, doc.dump(2));
        assert_world_save_rejected_and_direct_load_rejected("unreferenced_sub_resource_packed_scene");
    }
    {
        Json bad_scene_res = {
                {"__VERSION__", kSceneDocumentCurrentVersion},
                {"__META_TYPE__", "RESOURCE"},
                {"__TYPE__", "PackedScene"},
                {"__EXT_RESOURCES__", Json::array()},
                {"__RESOURCE__", Json::object()}
        };
        write_text(bad_scene_jres_path, bad_scene_res.dump(2));
        EXPECT_FALSE(ResourceLoader::Load(
                             bad_scene_jres_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore)
                             .IsValid());

        Json doc = Json::parse(robot_bytes);
        doc["__EXT_RESOURCES__"].push_back({
                {"__ID__", "bad_scene_res"},
                {"__TYPE__", "PackedScene"},
                {"__PATH__", bad_scene_jres_path}
        });
        write_text(robot_path, doc.dump(2));
        assert_world_save_rejected_and_direct_load_rejected("resource_kind_packed_scene_dependency");
    }

    // 5. Unknown properties remain forward-compatible, and restoring clean Robot.jscn loads and instantiates.
    {
        Json doc = Json::parse(robot_bytes);
        doc["__NODES__"][0]["properties"]["future_unknown_property"] = 12345;
        write_text(robot_path, doc.dump(2));
        EXPECT_TRUE(ResourceSaver::Save(packed_world, snapshot_path));
        expect_scene_loads_and_instantiates(snapshot_path, "Robot/Hand/Tip");
    }
    write_text(robot_path, robot_bytes);
    EXPECT_TRUE(ResourceSaver::Save(packed_world, snapshot_path));
    expect_scene_loads_and_instantiates(snapshot_path, "Robot/Hand/Tip");
}

TEST_F(TestResourceFormatScene, p22_12_replace_validates_staged_instance_state_and_preserves_rollback_and_identity) {
    using namespace gobot;
    using CacheMode = ResourceFormatLoader::CacheMode;

    const std::string hand_path = "res://p22_12_replace_hand.jscn";
    const std::string robot_path = "res://p22_12_replace_robot.jscn";
    const std::string world_path = "res://p22_12_replace_world.jscn";
    const std::string missing_dep_path = "res://p22_12_missing_dep.jscn";
    const std::string wrong_type_path = "res://p22_12_wrong_type.jres";

    auto save_hand = [&](bool include_sensor) {
        auto* hand = Object::New<Node3D>();
        hand->SetName("Hand");
        auto* tip = Object::New<Node3D>();
        tip->SetName("Tip");
        hand->AddChild(tip);
        if (include_sensor) {
            auto* sensor = Object::New<Node3D>();
            sensor->SetName("Sensor");
            hand->AddChild(sensor);
        }
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(hand));
        Object::Delete(hand);
        ASSERT_TRUE(ResourceSaver::Save(packed, hand_path));
    };

    auto read_text = [&](const std::string& res_path) -> std::string {
        std::ifstream in(project_settings.GlobalizePath(res_path), std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    };
    auto write_text = [&](const std::string& res_path, const std::string& content) {
        std::ofstream out(project_settings.GlobalizePath(res_path), std::ios::binary | std::ios::trunc);
        out << content;
        ASSERT_TRUE(out.good());
    };
    auto append_broken_second_instance = [](const std::string& source_bytes,
                                            const std::string& dep_path) -> std::string {
        Json doc = Json::parse(source_bytes);
        doc["__EXT_RESOURCES__"].push_back({
                {"__ID__", "99"},
                {"__PATH__", dep_path},
                {"__TYPE__", "PackedScene"},
        });
        doc["__NODES__"].push_back({
                {"type", "Node3D"},
                {"name", "BrokenSecond"},
                {"parent", 0},
                {"instance", "ExtResource(99)"},
        });
        return doc.dump(2);
    };

    ASSERT_TRUE(ResourceSaver::Save(MakeRef<PhysicsMaterial3D>(), wrong_type_path));
    ASSERT_FALSE(ResourceCache::Has(wrong_type_path));

    save_hand(false);
    auto cached_hand = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(hand_path, "PackedScene", CacheMode::Reuse));
    ASSERT_TRUE(cached_hand.IsValid());

    {
        auto* robot = Object::New<Node3D>();
        robot->SetName("Robot");
        Node* hand_inst = cached_hand->Instantiate();
        ASSERT_NE(hand_inst, nullptr);
        hand_inst->SetSceneInstance(cached_hand);
        ASSERT_TRUE(hand_inst->SetPropertyOverride(NodePath("Tip"), "position", Variant(Vector3(1.0, 2.0, 3.0))));
        robot->AddChild(hand_inst);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        Object::Delete(robot);
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
    }

    auto cached_robot = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(robot_path, "PackedScene", CacheMode::Replace));
    ASSERT_TRUE(cached_robot.IsValid());
    ASSERT_EQ(cached_robot->GetState()->GetNodeInstance(1).Get(), cached_hand.Get());

    {
        auto* world = Object::New<Node3D>();
        world->SetName("World");
        Node* robot_inst = cached_robot->Instantiate();
        ASSERT_NE(robot_inst, nullptr);
        robot_inst->SetSceneInstance(cached_robot);
        ASSERT_TRUE(robot_inst->SetPropertyOverride(NodePath("Hand/Tip"), "position", Variant(Vector3(4.0, 5.0, 6.0))));
        world->AddChild(robot_inst);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(world));
        Object::Delete(world);
        ASSERT_TRUE(ResourceSaver::Save(packed, world_path));
    }

    auto cached_world = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(world_path, "PackedScene", CacheMode::Replace));
    ASSERT_TRUE(cached_world.IsValid());
    ASSERT_EQ(cached_world->GetState()->GetNodeInstance(1).Get(), cached_robot.Get());

    const std::string robot_bytes = read_text(robot_path);
    const std::string world_bytes = read_text(world_path);

    // 1. Empty the cached Hand state in memory while disk files remain valid.
    cached_hand->SetState(MakeRef<SceneState>());
    ASSERT_EQ(cached_hand->GetState()->GetNodeCount(), 0u);

    // CacheMode::Ignore loads a private snapshot without mutating the empty cached Hand.
    {
        auto isolated = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(robot_path, "PackedScene", CacheMode::Ignore));
        ASSERT_TRUE(isolated.IsValid());
        EXPECT_EQ(cached_hand->GetState()->GetNodeCount(), 0u);
    }

    // An uncached scene loading with CacheMode::Reuse still rejects the empty cached Hand.
    {
        const std::string reuse_robot_path = "res://p22_12_reuse_robot.jscn";
        write_text(reuse_robot_path, robot_bytes);
        EXPECT_FALSE(ResourceLoader::Load(reuse_robot_path, "PackedScene", CacheMode::Reuse).IsValid());
        EXPECT_EQ(cached_hand->GetState()->GetNodeCount(), 0u);
    }

    // A failed CacheMode::Replace on Robot AFTER Hand has been loaded and staged into the
    // transaction must roll back without mutating cached Hand/Robot state or pointer identity:
    // test both a subsequent missing external dependency and a post-staging LoadSceneNodes failure
    // (after ResolveInspectionScene has inspected staged Hand).
    {
        const SceneState* hand_state_before = cached_hand->GetState().Get();
        const SceneState* robot_state_before = cached_robot->GetState().Get();
        ASSERT_EQ(cached_robot->GetState()->GetNodeCount(), 2u);

        // (a) Valid first dependency (Hand) stages cleanly, then second external dependency fails to load.
        write_text(robot_path, append_broken_second_instance(robot_bytes, missing_dep_path));
        EXPECT_FALSE(ResourceLoader::Load(robot_path, "PackedScene", CacheMode::Replace).IsValid());
        EXPECT_EQ(cached_hand->GetState().Get(), hand_state_before);
        EXPECT_EQ(cached_hand->GetState()->GetNodeCount(), 0u);
        EXPECT_EQ(cached_robot->GetState().Get(), robot_state_before);
        EXPECT_EQ(cached_robot->GetState()->GetNodeCount(), 2u);
        EXPECT_EQ(cached_robot->GetState()->GetNodeInstance(1).Get(), cached_hand.Get());
        EXPECT_EQ(ResourceCache::GetRef(hand_path).Get(), cached_hand.Get());
        EXPECT_EQ(ResourceCache::GetRef(robot_path).Get(), cached_robot.Get());

        // (b) Both external dependencies stage cleanly, LoadSceneNodes inspects staged Hand via
        // ResolveInspectionScene, then rejects the second instance whose loaded resource is not a PackedScene.
        write_text(robot_path, append_broken_second_instance(robot_bytes, wrong_type_path));
        EXPECT_FALSE(ResourceLoader::Load(robot_path, "PackedScene", CacheMode::Replace).IsValid());
        EXPECT_EQ(cached_hand->GetState().Get(), hand_state_before);
        EXPECT_EQ(cached_hand->GetState()->GetNodeCount(), 0u);
        EXPECT_EQ(cached_robot->GetState().Get(), robot_state_before);
        EXPECT_EQ(cached_robot->GetState()->GetNodeCount(), 2u);
        EXPECT_EQ(cached_robot->GetState()->GetNodeInstance(1).Get(), cached_hand.Get());
        EXPECT_EQ(ResourceCache::GetRef(hand_path).Get(), cached_hand.Get());
        EXPECT_EQ(ResourceCache::GetRef(robot_path).Get(), cached_robot.Get());
        EXPECT_FALSE(ResourceCache::Has(wrong_type_path));

        write_text(robot_path, robot_bytes);
    }

    // 2. CacheMode::Replace on Robot recovers the empty cached Hand from valid disk state,
    // preserves both cached identities, and keeps Robot's override on Hand/Tip Applied.
    {
        auto replaced_robot = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(robot_path, "PackedScene", CacheMode::Replace));
        ASSERT_TRUE(replaced_robot.IsValid());
        EXPECT_EQ(replaced_robot.Get(), cached_robot.Get());
        EXPECT_EQ(replaced_robot->GetState()->GetNodeInstance(1).Get(), cached_hand.Get());
        EXPECT_GT(cached_hand->GetState()->GetNodeCount(), 0u);

        const SceneState::NodeData* hand_node = replaced_robot->GetState()->GetNodeData(1);
        ASSERT_NE(hand_node, nullptr);
        ASSERT_EQ(hand_node->overrides.size(), 1u);
        EXPECT_EQ(hand_node->overrides[0].status, PropertyOverrideStatus::Applied);

        Node* inst = replaced_robot->Instantiate();
        ASSERT_NE(inst, nullptr);
        auto* tip = Object::PointerCastTo<Node3D>(inst->GetNodeOrNull(NodePath("Hand/Tip")));
        ASSERT_NE(tip, nullptr);
        EXPECT_TRUE(tip->GetPosition().isApprox(Vector3(1.0, 2.0, 3.0), CMP_EPSILON));
        Object::Delete(inst);
    }

    // 3. 3-level Replace (World -> Robot -> Hand): empty both cached Hand and cached Robot +
    // add new Sensor on disk + author World override targeting Hand/Sensor. Transitive staged
    // preview must resolve both the non-empty checks and Hand/Sensor override status, and any
    // post-staging failure must roll back BOTH staged Hand and staged Robot cleanly.
    save_hand(true);
    cached_hand->SetState(MakeRef<SceneState>());
    cached_robot->SetState(MakeRef<SceneState>());
    ASSERT_EQ(cached_hand->GetState()->GetNodeCount(), 0u);
    ASSERT_EQ(cached_robot->GetState()->GetNodeCount(), 0u);

    {
        Json updated_world = Json::parse(world_bytes);
        Json sensor_pos = updated_world["__NODES__"][1]["overrides"]["Hand/Tip"]["position"];
        sensor_pos["matrix_data"]["storage"] = Json::array({7.0, 8.0, 9.0});
        updated_world["__NODES__"][1]["overrides"]["Hand/Sensor"] = {
                {"position", sensor_pos}
        };
        const std::string updated_world_bytes = updated_world.dump(2);

        const SceneState* hand_state_before = cached_hand->GetState().Get();
        const SceneState* robot_state_before = cached_robot->GetState().Get();
        const SceneState* world_state_before = cached_world->GetState().Get();
        ASSERT_EQ(cached_world->GetState()->GetNodeData(1)->overrides.size(), 1u);

        // (a) Valid first dependency (Robot -> Hand) stages both Hand and Robot, then second
        // external dependency fails to load: both staged scenes must roll back untouched.
        write_text(world_path, append_broken_second_instance(updated_world_bytes, missing_dep_path));
        EXPECT_FALSE(ResourceLoader::Load(world_path, "PackedScene", CacheMode::Replace).IsValid());
        EXPECT_EQ(cached_hand->GetState().Get(), hand_state_before);
        EXPECT_EQ(cached_hand->GetState()->GetNodeCount(), 0u);
        EXPECT_EQ(cached_robot->GetState().Get(), robot_state_before);
        EXPECT_EQ(cached_robot->GetState()->GetNodeCount(), 0u);
        EXPECT_EQ(cached_world->GetState().Get(), world_state_before);
        EXPECT_EQ(cached_world->GetState()->GetNodeData(1)->overrides.size(), 1u);
        EXPECT_EQ(ResourceCache::GetRef(hand_path).Get(), cached_hand.Get());
        EXPECT_EQ(ResourceCache::GetRef(robot_path).Get(), cached_robot.Get());
        EXPECT_EQ(ResourceCache::GetRef(world_path).Get(), cached_world.Get());

        // (b) Robot -> Hand stages and World's LoadSceneNodes resolves the 3-level staged preview
        // (including Hand/Sensor override), then fails on the non-PackedScene second instance.
        write_text(world_path, append_broken_second_instance(updated_world_bytes, wrong_type_path));
        EXPECT_FALSE(ResourceLoader::Load(world_path, "PackedScene", CacheMode::Replace).IsValid());
        EXPECT_EQ(cached_hand->GetState().Get(), hand_state_before);
        EXPECT_EQ(cached_hand->GetState()->GetNodeCount(), 0u);
        EXPECT_EQ(cached_robot->GetState().Get(), robot_state_before);
        EXPECT_EQ(cached_robot->GetState()->GetNodeCount(), 0u);
        EXPECT_EQ(cached_world->GetState().Get(), world_state_before);
        EXPECT_EQ(cached_world->GetState()->GetNodeData(1)->overrides.size(), 1u);
        EXPECT_EQ(ResourceCache::GetRef(hand_path).Get(), cached_hand.Get());
        EXPECT_EQ(ResourceCache::GetRef(robot_path).Get(), cached_robot.Get());
        EXPECT_EQ(ResourceCache::GetRef(world_path).Get(), cached_world.Get());
        EXPECT_FALSE(ResourceCache::Has(wrong_type_path));

        write_text(world_path, updated_world_bytes);
        auto replaced_world = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(world_path, "PackedScene", CacheMode::Replace));
        ASSERT_TRUE(replaced_world.IsValid());
        EXPECT_EQ(replaced_world.Get(), cached_world.Get());
        EXPECT_EQ(replaced_world->GetState()->GetNodeInstance(1).Get(), cached_robot.Get());
        EXPECT_EQ(cached_robot->GetState()->GetNodeInstance(1).Get(), cached_hand.Get());
        EXPECT_EQ(cached_robot->GetState()->GetNodeCount(), 2u);
        EXPECT_EQ(cached_hand->GetState()->GetNodeCount(), 3u);

        const SceneState::NodeData* robot_node = replaced_world->GetState()->GetNodeData(1);
        ASSERT_NE(robot_node, nullptr);
        bool found_sensor_applied = false;
        for (const auto& ov : robot_node->overrides) {
            if (ov.target == NodePath("Hand/Sensor") && ov.property == "position") {
                EXPECT_EQ(ov.status, PropertyOverrideStatus::Applied);
                found_sensor_applied = true;
            }
        }
        EXPECT_TRUE(found_sensor_applied);

        Node* inst = replaced_world->Instantiate();
        ASSERT_NE(inst, nullptr);
        auto* tip = Object::PointerCastTo<Node3D>(inst->GetNodeOrNull(NodePath("Robot/Hand/Tip")));
        auto* sensor = Object::PointerCastTo<Node3D>(inst->GetNodeOrNull(NodePath("Robot/Hand/Sensor")));
        ASSERT_NE(tip, nullptr);
        ASSERT_NE(sensor, nullptr);
        EXPECT_TRUE(tip->GetPosition().isApprox(Vector3(4.0, 5.0, 6.0), CMP_EPSILON));
        EXPECT_TRUE(sensor->GetPosition().isApprox(Vector3(7.0, 8.0, 9.0), CMP_EPSILON));
        Object::Delete(inst);
    }
}

TEST_F(TestResourceFormatScene, p3_2b_groups_persistence_backward_compat_and_byte_identical_empty) {
    using namespace gobot;

    // 1. RTTR default construction for std::vector<std::string> succeeds cleanly.
    const Variant constructed = Type::get<std::vector<std::string>>().create();
    ASSERT_TRUE(constructed.is_valid());
    EXPECT_TRUE(constructed.is_sequential_container());
    EXPECT_TRUE(constructed.is_type<std::vector<std::string>>());

    // 2. Legacy v1 .jscn without any "groups" field loads cleanly with empty groups.
    const std::string legacy_path = "res://p3_2b_legacy_no_groups.jscn";
    {
        const std::string legacy_text = R"JSON({
    "__VERSION__": 1,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        {
            "type": "Node3D",
            "name": "LegacyRoot",
            "parent": -1,
            "properties": {}
        },
        {
            "type": "Node3D",
            "name": "LegacyChild",
            "parent": 0,
            "properties": {}
        }
    ]
})JSON";
        std::ofstream out(project_settings.GlobalizePath(legacy_path), std::ios::binary | std::ios::trunc);
        out << legacy_text;
    }
    {
        auto loaded = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(legacy_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(loaded.IsValid());
        Node* inst = loaded->Instantiate();
        ASSERT_NE(inst, nullptr);
        EXPECT_TRUE(inst->GetGroups().empty());
        EXPECT_TRUE(inst->GetPersistentGroups().empty());
        Node* child = inst->GetNodeOrNull(NodePath("LegacyChild"));
        ASSERT_NE(child, nullptr);
        EXPECT_TRUE(child->GetGroups().empty());
        Object::Delete(inst);
    }

    // 3. Groupless scene and runtime-group-only scene produce byte-identical .jscn with no "groups" key.
    const std::string empty_a_path = "res://p3_2b_empty_a.jscn";
    const std::string empty_b_path = "res://p3_2b_empty_b.jscn";
    auto read_bytes = [&](const std::string& res_path) -> std::string {
        std::ifstream in(project_settings.GlobalizePath(res_path), std::ios::binary);
        return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    };
    {
        auto* root = Object::New<Node3D>();
        root->SetName("PlainWorld");
        auto* child = Object::New<Node3D>();
        child->SetName("Actor");
        root->AddChild(child);

        auto packed_a = MakeRef<PackedScene>();
        ASSERT_TRUE(packed_a->Pack(root));
        ASSERT_TRUE(ResourceSaver::Save(packed_a, empty_a_path));

        // Add ONLY runtime groups; disk serialization must remain byte-identical with no "groups" key.
        root->AddToGroup("runtime_root", false);
        child->AddToGroup("runtime_actor", false);
        auto packed_b = MakeRef<PackedScene>();
        ASSERT_TRUE(packed_b->Pack(root));
        ASSERT_TRUE(ResourceSaver::Save(packed_b, empty_b_path));
        Object::Delete(root);

        const std::string bytes_a = read_bytes(empty_a_path);
        const std::string bytes_b = read_bytes(empty_b_path);
        EXPECT_EQ(bytes_a, bytes_b);
        const Json parsed_b = Json::parse(bytes_b);
        EXPECT_FALSE(parsed_b["__NODES__"][0]["properties"].contains("groups"));
        EXPECT_FALSE(parsed_b["__NODES__"][1]["properties"].contains("groups"));
    }

    // 4. Persistent groups round-trip sorted/deduped with UTF-8; runtime groups are never serialized.
    const std::string grouped_path = "res://p3_2b_grouped.jscn";
    {
        auto* root = Object::New<Node3D>();
        root->SetName("World");
        auto* actor = Object::New<Node3D>();
        actor->SetName("Actor");
        ASSERT_TRUE(actor->AddToGroup("zeta", true));
        ASSERT_TRUE(actor->AddToGroup("正常", true));
        ASSERT_TRUE(actor->AddToGroup("alpha", true));
        ASSERT_TRUE(actor->AddToGroup("alpha", false));      // dual flag: persists once
        ASSERT_TRUE(actor->AddToGroup("transient_rt", false)); // runtime-only: must not save
        root->AddChild(actor);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(root));
        ASSERT_TRUE(ResourceSaver::Save(packed, grouped_path));
        Object::Delete(root);

        const Json saved = LoadJsonFile(project_settings.GlobalizePath(grouped_path));
        EXPECT_FALSE(saved["__NODES__"][0]["properties"].contains("groups"));
        ASSERT_TRUE(saved["__NODES__"][1]["properties"].contains("groups"));
        EXPECT_EQ(saved["__NODES__"][1]["properties"]["groups"],
                  Json::array({"alpha", "zeta", "正常"}));

        auto reloaded = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(grouped_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(reloaded.IsValid());
        auto* tree = Object::New<SceneTree>();
        tree->Initialize();
        Node* inst = reloaded->Instantiate();
        ASSERT_NE(inst, nullptr);
        tree->GetRoot()->AddChild(inst);

        Node* inst_actor = inst->GetNodeOrNull(NodePath("Actor"));
        ASSERT_NE(inst_actor, nullptr);
        EXPECT_EQ(inst_actor->GetPersistentGroups(), (std::vector<std::string>{"alpha", "zeta", "正常"}));
        EXPECT_EQ(inst_actor->GetGroups(), (std::vector<std::string>{"alpha", "zeta", "正常"}));
        EXPECT_FALSE(inst_actor->IsInRuntimeGroup("alpha"));
        EXPECT_FALSE(inst_actor->IsInGroup("transient_rt"));
        EXPECT_EQ(tree->GetNodesInGroup("正常"), (std::vector<Node*>{inst_actor}));

        tree->Finalize();
        Object::Delete(tree);
    }

    // 5. Hand-edited .jscn with unsorted/duplicate groups canonicalizes on load.
    const std::string uncanon_path = "res://p3_2b_uncanonicalized.jscn";
    {
        const std::string uncanon_text = R"JSON({
    "__VERSION__": 1,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        {
            "type": "Node3D",
            "name": "UncanonRoot",
            "parent": -1,
            "properties": {
                "groups": ["zeta", "alpha", "zeta", "mid"]
            }
        }
    ]
})JSON";
        std::ofstream out(project_settings.GlobalizePath(uncanon_path), std::ios::binary | std::ios::trunc);
        out << uncanon_text;
    }
    {
        auto loaded = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(uncanon_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(loaded.IsValid());
        const SceneState::NodeData* root_data = loaded->GetState()->GetNodeData(0);
        ASSERT_NE(root_data, nullptr);
        bool found_groups = false;
        for (const auto& prop : root_data->properties) {
            if (prop.name == "groups") {
                found_groups = true;
                EXPECT_EQ(prop.value.get_value<std::vector<std::string>>(),
                          (std::vector<std::string>{"alpha", "mid", "zeta"}));
            }
        }
        EXPECT_TRUE(found_groups);
        Node* inst = loaded->Instantiate();
        ASSERT_NE(inst, nullptr);
        EXPECT_EQ(inst->GetPersistentGroups(), (std::vector<std::string>{"alpha", "mid", "zeta"}));
        Object::Delete(inst);
    }
}

TEST_F(TestResourceFormatScene, p3_2b_groups_validation_rejects_malformed_json_and_preserves_atomicity) {
    using namespace gobot;

    // 1. Seed a valid cached PackedScene so we can verify atomic reload failure.
    const std::string scene_path = "res://p3_2b_valid_atomic.jscn";
    {
        auto* root = Object::New<Node3D>();
        root->SetName("ValidRoot");
        ASSERT_TRUE(root->AddToGroup("baseline", true));
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(root));
        ASSERT_TRUE(ResourceSaver::Save(packed, scene_path));
        Object::Delete(root);
    }
    auto cached_valid = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(scene_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(cached_valid.IsValid());
    const SceneState* state_before = cached_valid->GetState().Get();

    const std::vector<Json> invalid_group_payloads = {
            Json("robots"),
            Json(nullptr),
            Json(42),
            Json::object(),
            Json::array({123}),
            Json::array({"ok", nullptr}),
            Json::array({"ok", true}),
            Json::array({"ok", ""}),
            Json::array({"ok", " leading"}),
            Json::array({"ok", "trailing "}),
            Json::array({"ok", "bad\nname"}),
            Json::array({"ok", "bad\x7fname"}),
            Json::array({"ok", std::string(Node::kMaxGroupNameLength + 1, 'a')}),
    };

    LOG_OFF;
    for (const Json& bad_payload : invalid_group_payloads) {
        Json doc = {
                {"__VERSION__", 1},
                {"__META_TYPE__", "SCENE"},
                {"__TYPE__", "PackedScene"},
                {"__EXT_RESOURCES__", Json::array()},
                {"__SUB_RESOURCES__", Json::array()},
                {"__NODES__",
                 Json::array({
                         {
                                 {"type", "Node3D"},
                                 {"name", "BadRoot"},
                                 {"parent", -1},
                                 {"properties", {{"groups", bad_payload}}},
                         },
                 })},
        };

        std::string validation_error;
        EXPECT_FALSE(ValidateSceneDocument(doc, scene_path, nullptr, &validation_error))
                << "Expected validation failure for payload: " << bad_payload.dump();
        EXPECT_FALSE(validation_error.empty());

        std::ofstream out(project_settings.GlobalizePath(scene_path), std::ios::binary | std::ios::trunc);
        out << doc.dump(2);
        out.close();

        auto failed_reload = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(scene_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
        EXPECT_FALSE(failed_reload.IsValid())
                << "Expected ResourceLoader::Load failure for payload: " << bad_payload.dump();
        // Atomic CacheMode::Replace: cached scene remains untouched!
        EXPECT_EQ(cached_valid->GetState().Get(), state_before);
        EXPECT_EQ(cached_valid->GetState()->GetNodeData(0)->name, "ValidRoot");
    }

    // Raw invalid UTF-8 bytes in JSON file must also be rejected atomically.
    {
        std::ofstream out(project_settings.GlobalizePath(scene_path), std::ios::binary | std::ios::trunc);
        out << "{\"__VERSION__\":1,\"__META_TYPE__\":\"SCENE\",\"__TYPE__\":\"PackedScene\","
               "\"__EXT_RESOURCES__\":[],\"__SUB_RESOURCES__\":[],"
               "\"__NODES__\":[{\"type\":\"Node3D\",\"name\":\"Utf8Bad\",\"parent\":-1,"
               "\"properties\":{\"groups\":[\"\xFF\"]}}]}";
        out.close();
        EXPECT_FALSE(ResourceLoader::Load(scene_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace).IsValid());
        EXPECT_EQ(cached_valid->GetState().Get(), state_before);
    }

    // 2. Programmatically invalid SceneState: atomic Save refuses to clobber existing file, Instantiate fails cleanly.
    const std::string atomic_save_path = "res://p3_2b_atomic_save_target.jscn";
    {
        auto* good = Object::New<Node3D>();
        good->SetName("GoodOnDisk");
        ASSERT_TRUE(good->AddToGroup("safe", true));
        auto good_packed = MakeRef<PackedScene>();
        ASSERT_TRUE(good_packed->Pack(good));
        ASSERT_TRUE(ResourceSaver::Save(good_packed, atomic_save_path));
        Object::Delete(good);

        std::ifstream in_before(project_settings.GlobalizePath(atomic_save_path), std::ios::binary);
        const std::string bytes_before((std::istreambuf_iterator<char>(in_before)), std::istreambuf_iterator<char>());

        auto bad_state = Ref<SceneState>(Object::New<SceneState>());
        SceneState::NodeData bad_node;
        bad_node.type = "Node3D";
        bad_node.name = "BadProgrammatic";
        bad_node.parent = -1;
        bad_node.properties.push_back({"groups", Variant(std::vector<std::string>{"ok", " bad"})});
        bad_state->AddNode(bad_node);

        auto bad_packed = MakeRef<PackedScene>();
        bad_packed->SetState(bad_state);
        EXPECT_FALSE(ResourceSaver::Save(bad_packed, atomic_save_path));
        EXPECT_EQ(bad_packed->Instantiate(), nullptr);

        std::ifstream in_after(project_settings.GlobalizePath(atomic_save_path), std::ios::binary);
        const std::string bytes_after((std::istreambuf_iterator<char>(in_after)), std::istreambuf_iterator<char>());
        EXPECT_EQ(bytes_before, bytes_after);
    }

    // 3. Invalid "groups" inside scene instance "overrides" is marked Rejected without mutating inherited groups.
    const std::string prefab_path = "res://p3_2b_rejected_override_prefab.jscn";
    const std::string host_path = "res://p3_2b_rejected_override_host.jscn";
    {
        auto* prefab = Object::New<Node3D>();
        prefab->SetName("Bot");
        auto* arm = Object::New<Node3D>();
        arm->SetName("Arm");
        ASSERT_TRUE(arm->AddToGroup("manipulator", true));
        auto* hand = Object::New<Node3D>();
        hand->SetName("Hand");
        ASSERT_TRUE(hand->AddToGroup("end_effector", true));
        prefab->AddChild(arm);
        prefab->AddChild(hand);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(prefab));
        ASSERT_TRUE(ResourceSaver::Save(packed, prefab_path));
        Object::Delete(prefab);
    }
    {
        const std::string host_text = R"JSON({
    "__VERSION__": 1,
    "__META_TYPE__": "SCENE",
    "__TYPE__": "PackedScene",
    "__EXT_RESOURCES__": [
        {"__ID__": "1_bot", "__PATH__": "res://p3_2b_rejected_override_prefab.jscn", "__TYPE__": "PackedScene"}
    ],
    "__SUB_RESOURCES__": [],
    "__NODES__": [
        {"type": "Node3D", "name": "World", "parent": -1, "properties": {}},
        {
            "type": "Node3D",
            "name": "BotInst",
            "parent": 0,
            "instance": "ExtResource(1_bot)",
            "overrides": {
                "Arm": {"groups": [123]},
                "Hand": {"groups": ["ok", " bad"]}
            }
        }
    ]
})JSON";
        std::ofstream out(project_settings.GlobalizePath(host_path), std::ios::binary | std::ios::trunc);
        out << host_text;
    }
    auto host_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(host_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    LOG_ON;
    ASSERT_TRUE(host_scene.IsValid());
    Node* world = host_scene->Instantiate();
    ASSERT_NE(world, nullptr);
    Node* bot_inst = world->GetNodeOrNull(NodePath("BotInst"));
    Node* arm = world->GetNodeOrNull(NodePath("BotInst/Arm"));
    Node* hand = world->GetNodeOrNull(NodePath("BotInst/Hand"));
    ASSERT_NE(bot_inst, nullptr);
    ASSERT_NE(arm, nullptr);
    ASSERT_NE(hand, nullptr);

    // Inherited groups remain completely intact (atomic: "ok" was NOT partially applied to Hand!).
    EXPECT_EQ(arm->GetPersistentGroups(), (std::vector<std::string>{"manipulator"}));
    EXPECT_EQ(hand->GetPersistentGroups(), (std::vector<std::string>{"end_effector"}));

    PropertyOverride arm_rec;
    ASSERT_TRUE(bot_inst->TryGetPropertyOverrideRecord(NodePath("Arm"), "groups", &arm_rec));
    EXPECT_EQ(arm_rec.status, PropertyOverrideStatus::Rejected);
    ASSERT_TRUE(arm_rec.raw_json.has_value());
    EXPECT_EQ(*arm_rec.raw_json, Json::array({123}));

    PropertyOverride hand_rec;
    ASSERT_TRUE(bot_inst->TryGetPropertyOverrideRecord(NodePath("Hand"), "groups", &hand_rec));
    EXPECT_EQ(hand_rec.status, PropertyOverrideStatus::Rejected);
    Object::Delete(world);
}

TEST_F(TestResourceFormatScene, p3_2b_groups_instance_inheritance_overrides_explicit_empty_and_source_propagation) {
    using namespace gobot;

    const std::string robot_path = "res://p3_2b_robot.jscn";
    const std::string squad_path = "res://p3_2b_squad.jscn";
    const std::string world_path = "res://p3_2b_world.jscn";
    const std::string flattened_path = "res://p3_2b_world_flattened.jscn";

    // 1. Author source prefab robot.jscn.
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        ASSERT_TRUE(robot->AddToGroup("robots", true));
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        ASSERT_TRUE(arm->AddToGroup("manipulator", true));
        ASSERT_TRUE(arm->AddToGroup("robots", true));
        auto* sensor = Object::New<Sensor3D>();
        sensor->SetName("Sensor");
        robot->AddChild(arm);
        robot->AddChild(sensor);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
        Object::Delete(robot);
    }

    auto robot_asset = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(robot_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(robot_asset.IsValid());

    // 2. Author nested prefab squad.jscn that instances robot.jscn and overrides Arm -> [] explicitly.
    {
        auto* squad = Object::New<Node3D>();
        squad->SetName("Squad");
        Node* member = robot_asset->Instantiate();
        ASSERT_NE(member, nullptr);
        member->SetName("Member");
        member->SetSceneInstance(robot_asset);
        squad->AddChild(member);
        ASSERT_TRUE(member->SetPropertyOverride(NodePath("Arm"), "groups", Variant(std::vector<std::string>{})));

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(squad));
        ASSERT_TRUE(ResourceSaver::Save(packed, squad_path));
        Object::Delete(squad);
    }

    auto squad_asset = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(squad_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(squad_asset.IsValid());

    // 3. Author world.jscn with RobotA (inherited), RobotB (root/Arm=[]/Sensor overrides), SquadInst (nested).
    {
        auto* world = Object::New<Node3D>();
        world->SetName("World");

        Node* robot_a = robot_asset->Instantiate();
        robot_a->SetName("RobotA");
        robot_a->SetSceneInstance(robot_asset);
        world->AddChild(robot_a);

        Node* robot_b = robot_asset->Instantiate();
        robot_b->SetName("RobotB");
        robot_b->SetSceneInstance(robot_asset);
        world->AddChild(robot_b);
        // Uncanonicalized input must be canonicalized in override record and on disk.
        ASSERT_TRUE(robot_b->SetPropertyOverride(
                NodePath("."), "groups", Variant(std::vector<std::string>{"team_b", "agents", "team_b"})));
        // Explicit empty override clears inherited ["manipulator", "robots"].
        ASSERT_TRUE(robot_b->SetPropertyOverride(
                NodePath("Arm"), "groups", Variant(std::vector<std::string>{})));
        ASSERT_TRUE(robot_b->SetPropertyOverride(
                NodePath("Sensor"), "groups", Variant(std::vector<std::string>{"foot_sensors"})));

        Node* squad_inst = squad_asset->Instantiate();
        squad_inst->SetName("SquadInst");
        squad_inst->SetSceneInstance(squad_asset);
        world->AddChild(squad_inst);

        auto packed_world = MakeRef<PackedScene>();
        ASSERT_TRUE(packed_world->Pack(world));
        ASSERT_TRUE(ResourceSaver::Save(packed_world, world_path));
        Object::Delete(world);
    }

    // Check serialized JSON distinguishes absent (RobotA) vs explicit groups: [] (RobotB/Arm).
    {
        const Json world_json = LoadJsonFile(project_settings.GlobalizePath(world_path));
        EXPECT_FALSE(world_json["__NODES__"][1].contains("overrides"));
        ASSERT_TRUE(world_json["__NODES__"][2].contains("overrides"));
        const Json& ov_b = world_json["__NODES__"][2]["overrides"];
        EXPECT_EQ(ov_b["."]["groups"], Json::array({"agents", "team_b"}));
        ASSERT_TRUE(ov_b.contains("Arm") && ov_b["Arm"].contains("groups"));
        EXPECT_EQ(ov_b["Arm"]["groups"], Json::array());
        EXPECT_EQ(ov_b["Sensor"]["groups"], Json::array({"foot_sensors"}));
    }

    // 4. Reload world.jscn into a SceneTree and verify inheritance, overrides, inherited queries, and indices.
    {
        auto reloaded_world = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
        ASSERT_TRUE(reloaded_world.IsValid());

        auto* tree = Object::New<SceneTree>();
        tree->Initialize();
        Node* world = reloaded_world->Instantiate();
        ASSERT_NE(world, nullptr);
        tree->GetRoot()->AddChild(world);

        Node* robot_a = world->GetNodeOrNull(NodePath("RobotA"));
        Node* arm_a = world->GetNodeOrNull(NodePath("RobotA/Arm"));
        Node* sensor_a = world->GetNodeOrNull(NodePath("RobotA/Sensor"));
        Node* robot_b = world->GetNodeOrNull(NodePath("RobotB"));
        Node* arm_b = world->GetNodeOrNull(NodePath("RobotB/Arm"));
        Node* sensor_b = world->GetNodeOrNull(NodePath("RobotB/Sensor"));
        Node* nested_arm = world->GetNodeOrNull(NodePath("SquadInst/Member/Arm"));
        ASSERT_NE(robot_a, nullptr);
        ASSERT_NE(arm_a, nullptr);
        ASSERT_NE(sensor_a, nullptr);
        ASSERT_NE(robot_b, nullptr);
        ASSERT_NE(arm_b, nullptr);
        ASSERT_NE(sensor_b, nullptr);
        ASSERT_NE(nested_arm, nullptr);

        EXPECT_EQ(robot_a->GetPersistentGroups(), (std::vector<std::string>{"robots"}));
        EXPECT_EQ(arm_a->GetPersistentGroups(), (std::vector<std::string>{"manipulator", "robots"}));
        EXPECT_TRUE(sensor_a->GetPersistentGroups().empty());

        EXPECT_EQ(robot_b->GetPersistentGroups(), (std::vector<std::string>{"agents", "team_b"}));
        EXPECT_TRUE(arm_b->GetPersistentGroups().empty());
        EXPECT_TRUE(robot_b->HasPropertyOverride(NodePath("Arm"), "groups"));
        EXPECT_EQ(sensor_b->GetPersistentGroups(), (std::vector<std::string>{"foot_sensors"}));
        EXPECT_TRUE(nested_arm->GetPersistentGroups().empty());

        EXPECT_EQ(robot_b->GetInheritedProperty(NodePath("Arm"), "groups").get_value<std::vector<std::string>>(),
                  (std::vector<std::string>{"manipulator", "robots"}));
        EXPECT_TRUE(robot_b->GetInheritedProperty(NodePath("Sensor"), "groups")
                            .get_value<std::vector<std::string>>()
                            .empty());
        EXPECT_TRUE(reloaded_world->GetInheritedProperty(NodePath("SquadInst/Member/Arm"), "groups")
                            .get_value<std::vector<std::string>>()
                            .empty());

        EXPECT_EQ(tree->GetNodesInGroup("manipulator"), (std::vector<Node*>{arm_a}));
        EXPECT_EQ(tree->GetNodesInGroup("foot_sensors"), (std::vector<Node*>{sensor_b}));
        EXPECT_EQ(tree->GetNodesInGroup("agents"), (std::vector<Node*>{robot_b}));

        tree->Finalize();
        Object::Delete(tree);
    }

    // 5. Source asset propagation: update robot.jscn Arm -> ["manipulator", "robots", "v2_tag"].
    {
        auto* robot = Object::New<Robot3D>();
        robot->SetName("Robot");
        ASSERT_TRUE(robot->AddToGroup("robots", true));
        auto* arm = Object::New<Link3D>();
        arm->SetName("Arm");
        ASSERT_TRUE(arm->AddToGroup("manipulator", true));
        ASSERT_TRUE(arm->AddToGroup("robots", true));
        ASSERT_TRUE(arm->AddToGroup("v2_tag", true));
        auto* sensor = Object::New<Sensor3D>();
        sensor->SetName("Sensor");
        robot->AddChild(arm);
        robot->AddChild(sensor);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(robot));
        ASSERT_TRUE(ResourceSaver::Save(packed, robot_path));
        Object::Delete(robot);
    }
    {
        auto reloaded_world = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(world_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
        ASSERT_TRUE(reloaded_world.IsValid());
        Node* world = reloaded_world->Instantiate();
        ASSERT_NE(world, nullptr);

        Node* arm_a = world->GetNodeOrNull(NodePath("RobotA/Arm"));
        Node* arm_b = world->GetNodeOrNull(NodePath("RobotB/Arm"));
        Node* sensor_b = world->GetNodeOrNull(NodePath("RobotB/Sensor"));
        Node* nested_arm = world->GetNodeOrNull(NodePath("SquadInst/Member/Arm"));
        ASSERT_NE(arm_a, nullptr);
        ASSERT_NE(arm_b, nullptr);
        ASSERT_NE(sensor_b, nullptr);
        ASSERT_NE(nested_arm, nullptr);

        // Unoverridden RobotA/Arm propagates source update; explicit [] overrides on RobotB/Arm & SquadInst stay empty.
        EXPECT_EQ(arm_a->GetPersistentGroups(), (std::vector<std::string>{"manipulator", "robots", "v2_tag"}));
        EXPECT_TRUE(arm_b->GetPersistentGroups().empty());
        EXPECT_TRUE(nested_arm->GetPersistentGroups().empty());

        // 6. ExportFlattenedSnapshot bakes effective persistent groups only (omits empty & runtime groups).
        ASSERT_TRUE(arm_a->AddToGroup("runtime_not_exported", false));
        FlattenedExportReport report;
        ASSERT_TRUE(PackedScene::ExportFlattenedSnapshot(world, flattened_path, &report));
        EXPECT_GT(report.flattened_instance_count, 0u);

        const Json flat_json = LoadJsonFile(project_settings.GlobalizePath(flattened_path));
        for (const Json& node_json : flat_json["__NODES__"]) {
            EXPECT_FALSE(node_json.contains("instance"));
            EXPECT_FALSE(node_json.contains("overrides"));
            if (node_json["properties"].contains("groups")) {
                EXPECT_FALSE(node_json["properties"]["groups"].empty());
            }
        }

        auto flat_scene = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(flattened_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(flat_scene.IsValid());
        Node* flat_world = flat_scene->Instantiate();
        ASSERT_NE(flat_world, nullptr);
        EXPECT_EQ(flat_world->GetNodeOrNull(NodePath("RobotA/Arm"))->GetPersistentGroups(),
                  (std::vector<std::string>{"manipulator", "robots", "v2_tag"}));
        EXPECT_FALSE(flat_world->GetNodeOrNull(NodePath("RobotA/Arm"))->IsInGroup("runtime_not_exported"));
        EXPECT_TRUE(flat_world->GetNodeOrNull(NodePath("RobotB/Arm"))->GetPersistentGroups().empty());
        EXPECT_EQ(flat_world->GetNodeOrNull(NodePath("RobotB/Sensor"))->GetPersistentGroups(),
                  (std::vector<std::string>{"foot_sensors"}));
        EXPECT_TRUE(flat_world->GetNodeOrNull(NodePath("SquadInst/Member/Arm"))->GetPersistentGroups().empty());

        Object::Delete(flat_world);
        Object::Delete(world);
    }
}

TEST_F(TestResourceFormatScene, s47a2_export_flattened_snapshot_rejects_duplicate_and_nested_module_stable_ids) {
    using namespace gobot;

    const std::filesystem::path dir =
            std::filesystem::path(project_settings.GetProjectPath()) / "s47a2_conflict_tests";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    struct DirCleanup {
        std::filesystem::path path;
        ~DirCleanup() {
            std::error_code cleanup_ec;
            std::filesystem::remove_all(path, cleanup_ec);
        }
    } cleanup{dir};

    auto read_bytes = [&](const std::string& res_path) -> std::string {
        std::ifstream in(project_settings.GlobalizePath(res_path), std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    };
    auto write_bytes = [&](const std::string& res_path, const std::string& content) {
        std::ofstream out(project_settings.GlobalizePath(res_path), std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out.write(content.data(), static_cast<std::streamsize>(content.size()));
    };
    auto count_temp_files = [&]() -> std::size_t {
        std::size_t count = 0;
        for (const auto& entry : std::filesystem::directory_iterator(dir)) {
            if (entry.path().filename().string().starts_with(".gobot-save-")) {
                ++count;
            }
        }
        return count;
    };

    const std::string tool_path = "res://s47a2_conflict_tests/shared_tool.jscn";
    const std::string finger_path = "res://s47a2_conflict_tests/finger.jscn";
    const std::string gripper_path = "res://s47a2_conflict_tests/gripper.jscn";
    const std::string dual_finger_gripper_path = "res://s47a2_conflict_tests/dual_finger_gripper.jscn";
    const std::string arm_path = "res://s47a2_conflict_tests/arm.jscn";
    const std::string existing_snap_path = "res://s47a2_conflict_tests/existing_snapshot.jscn";
    const std::string new_snap_path = "res://s47a2_conflict_tests/never_created.jscn";
    const std::string sentinel = "SENTINEL_EXISTING_FLATTENED_SNAPSHOT_V1\n";
    write_bytes(existing_snap_path, sentinel);

    // Build reusable SharedTool module (authored child stable_ids: "palm", "suction_pad").
    {
        auto* tool = Object::New<Node3D>();
        tool->SetName("SharedTool");
        auto* palm = Object::New<Link3D>();
        palm->SetName("palm");
        palm->SetStableId("palm");
        auto* pad = Object::New<AttachmentPad3D>();
        pad->SetName("suction_pad");
        pad->SetStableId("suction_pad");
        palm->AddChild(pad);
        tool->AddChild(palm);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(tool));
        ASSERT_TRUE(ResourceSaver::Save(packed, tool_path));
        Object::Delete(tool);
    }
    Ref<PackedScene> tool_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(tool_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(tool_scene.IsValid());

    // 1. Instantiating the same module twice (even with distinct instance root stable_ids!)
    //    must be rejected before writing because flattened .jscn drops instance scoping.
    {
        auto* world = Object::New<Node3D>();
        world->SetName("World");

        Node* left = tool_scene->Instantiate();
        ASSERT_NE(left, nullptr);
        left->SetName("LeftTool");
        left->SetSceneInstance(tool_scene);
        left->SetStableId("left_tool");
        ASSERT_TRUE(left->SetPropertyOverride(NodePath("."), "stable_id", Variant(std::string("left_tool"))));
        world->AddChild(left);

        Node* right = tool_scene->Instantiate();
        ASSERT_NE(right, nullptr);
        right->SetName("RightTool");
        right->SetSceneInstance(tool_scene);
        right->SetStableId("right_tool");
        ASSERT_TRUE(right->SetPropertyOverride(NodePath("."), "stable_id", Variant(std::string("right_tool"))));
        world->AddChild(right);

        // Confirm live scene has distinct InstanceScoped identities, yet flattened export still rejects!
        Node* left_palm = world->GetNodeOrNull(NodePath("LeftTool/palm"));
        Node* right_palm = world->GetNodeOrNull(NodePath("RightTool/palm"));
        ASSERT_NE(left_palm, nullptr);
        ASSERT_NE(right_palm, nullptr);
        EXPECT_NE(ResolveNodeStableIdentity(left_palm, world).stable_id,
                  ResolveNodeStableIdentity(right_palm, world).stable_id);

        FlattenedExportReport report;
        EXPECT_FALSE(PackedScene::ExportFlattenedSnapshot(world, existing_snap_path, &report));
        EXPECT_TRUE(report.HasIdentityConflicts());
        ASSERT_EQ(report.identity_conflicts.size(), 2u);
        EXPECT_EQ(report.identity_conflicts[0].stable_key, "palm");
        EXPECT_EQ(report.identity_conflicts[0].first_node_path, "/World/LeftTool/palm");
        EXPECT_EQ(report.identity_conflicts[0].second_node_path, "/World/RightTool/palm");
        EXPECT_EQ(report.identity_conflicts[1].stable_key, "suction_pad");
        EXPECT_EQ(report.identity_conflicts[1].first_node_path, "/World/LeftTool/palm/suction_pad");
        EXPECT_EQ(report.identity_conflicts[1].second_node_path, "/World/RightTool/palm/suction_pad");
        EXPECT_NE(report.error.find("palm"), std::string::npos) << report.error;
        EXPECT_NE(report.error.find("/World/LeftTool/palm"), std::string::npos) << report.error;
        EXPECT_NE(report.error.find("/World/RightTool/palm"), std::string::npos) << report.error;
        EXPECT_NE(report.error.find("suction_pad"), std::string::npos) << report.error;

        // Pre-existing target file bytes MUST remain untouched, and no temp file may be created.
        EXPECT_EQ(read_bytes(existing_snap_path), sentinel);
        EXPECT_EQ(count_temp_files(), 0u);

        // Non-existent target file must NOT be created on conflict.
        FlattenedExportReport report2;
        EXPECT_FALSE(PackedScene::ExportFlattenedSnapshot(world, new_snap_path, &report2));
        EXPECT_FALSE(std::filesystem::exists(project_settings.GlobalizePath(new_snap_path)));

        // Zero silent ID regeneration or mutation on live scene.
        EXPECT_EQ(left_palm->GetStableId(), "palm");
        EXPECT_EQ(right_palm->GetStableId(), "palm");
        EXPECT_EQ(left->GetStableId(), "left_tool");
        EXPECT_EQ(right->GetStableId(), "right_tool");
        EXPECT_TRUE(left->GetSceneInstance().IsValid());
        EXPECT_TRUE(right->GetSceneInstance().IsValid());

        Object::Delete(world);
    }

    // 2. Multi-level nested instances producing duplicate IDs (3-level Arm -> Gripper -> Finger -> tip,
    //    plus single Gripper internally instantiating Finger twice).
    {
        auto* finger = Object::New<Node3D>();
        finger->SetName("Finger");
        auto* tip = Object::New<Node3D>();
        tip->SetName("tip");
        tip->SetStableId("finger_tip");
        finger->AddChild(tip);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(finger));
        ASSERT_TRUE(ResourceSaver::Save(packed, finger_path));
        Object::Delete(finger);
    }
    Ref<PackedScene> finger_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(finger_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(finger_scene.IsValid());

    {
        auto* gripper = Object::New<Node3D>();
        gripper->SetName("Gripper");
        gripper->SetStableId("gripper");
        Node* finger_inst = finger_scene->Instantiate();
        ASSERT_NE(finger_inst, nullptr);
        finger_inst->SetName("Finger");
        finger_inst->SetSceneInstance(finger_scene);
        gripper->AddChild(finger_inst);
        auto* cam = Object::New<Camera3D>();
        cam->SetName("Cam");
        cam->SetStableId("wrist_cam");
        gripper->AddChild(cam);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(gripper));
        ASSERT_TRUE(ResourceSaver::Save(packed, gripper_path));
        Object::Delete(gripper);
    }
    Ref<PackedScene> gripper_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(gripper_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(gripper_scene.IsValid());

    {
        auto* dual_gripper = Object::New<Node3D>();
        dual_gripper->SetName("DualGripper");
        Node* left_finger = finger_scene->Instantiate();
        left_finger->SetName("LeftFinger");
        left_finger->SetSceneInstance(finger_scene);
        left_finger->SetStableId("left_finger");
        ASSERT_TRUE(left_finger->SetPropertyOverride(NodePath("."), "stable_id", Variant(std::string("left_finger"))));
        dual_gripper->AddChild(left_finger);
        Node* right_finger = finger_scene->Instantiate();
        right_finger->SetName("RightFinger");
        right_finger->SetSceneInstance(finger_scene);
        right_finger->SetStableId("right_finger");
        ASSERT_TRUE(right_finger->SetPropertyOverride(NodePath("."), "stable_id", Variant(std::string("right_finger"))));
        dual_gripper->AddChild(right_finger);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(dual_gripper));
        ASSERT_TRUE(ResourceSaver::Save(packed, dual_finger_gripper_path));
        Object::Delete(dual_gripper);
    }
    Ref<PackedScene> dual_gripper_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(dual_finger_gripper_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(dual_gripper_scene.IsValid());

    {
        auto* arm = Object::New<Node3D>();
        arm->SetName("Arm");
        Node* gripper_inst = gripper_scene->Instantiate();
        ASSERT_NE(gripper_inst, nullptr);
        gripper_inst->SetName("Gripper");
        gripper_inst->SetSceneInstance(gripper_scene);
        arm->AddChild(gripper_inst);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(arm));
        ASSERT_TRUE(ResourceSaver::Save(packed, arm_path));
        Object::Delete(arm);
    }
    Ref<PackedScene> arm_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(arm_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(arm_scene.IsValid());

    // 2a. Two 3-level nested Arm instances -> duplicate "gripper", "finger_tip", "wrist_cam".
    {
        auto* world = Object::New<Node3D>();
        world->SetName("NestedWorld");
        Node* arm_a = arm_scene->Instantiate();
        arm_a->SetName("ArmA");
        arm_a->SetSceneInstance(arm_scene);
        arm_a->SetStableId("arm_a");
        ASSERT_TRUE(arm_a->SetPropertyOverride(NodePath("."), "stable_id", Variant(std::string("arm_a"))));
        world->AddChild(arm_a);
        Node* arm_b = arm_scene->Instantiate();
        arm_b->SetName("ArmB");
        arm_b->SetSceneInstance(arm_scene);
        arm_b->SetStableId("arm_b");
        ASSERT_TRUE(arm_b->SetPropertyOverride(NodePath("."), "stable_id", Variant(std::string("arm_b"))));
        world->AddChild(arm_b);

        FlattenedExportReport report;
        EXPECT_FALSE(PackedScene::ExportFlattenedSnapshot(world, existing_snap_path, &report));
        EXPECT_TRUE(report.HasIdentityConflicts());
        EXPECT_NE(report.error.find("finger_tip"), std::string::npos) << report.error;
        EXPECT_NE(report.error.find("/NestedWorld/ArmA/Gripper/Finger/tip"), std::string::npos) << report.error;
        EXPECT_NE(report.error.find("/NestedWorld/ArmB/Gripper/Finger/tip"), std::string::npos) << report.error;
        EXPECT_NE(report.error.find("gripper"), std::string::npos) << report.error;
        EXPECT_EQ(read_bytes(existing_snap_path), sentinel);
        Object::Delete(world);
    }

    // 2b. Single top-level instance whose nested child asset instantiates Finger twice.
    {
        auto* world = Object::New<Node3D>();
        world->SetName("SingleOuterWorld");
        Node* dg = dual_gripper_scene->Instantiate();
        dg->SetName("DualGripper");
        dg->SetSceneInstance(dual_gripper_scene);
        world->AddChild(dg);

        FlattenedExportReport report;
        EXPECT_FALSE(PackedScene::ExportFlattenedSnapshot(world, existing_snap_path, &report));
        EXPECT_TRUE(report.HasIdentityConflicts());
        ASSERT_EQ(report.identity_conflicts.size(), 1u);
        EXPECT_EQ(report.identity_conflicts[0].stable_key, "finger_tip");
        EXPECT_EQ(report.identity_conflicts[0].first_node_path, "/SingleOuterWorld/DualGripper/LeftFinger/tip");
        EXPECT_EQ(report.identity_conflicts[0].second_node_path, "/SingleOuterWorld/DualGripper/RightFinger/tip");
        EXPECT_EQ(read_bytes(existing_snap_path), sentinel);
        Object::Delete(world);
    }

    // 3. Different node names with identical stable_id (ordinary nodes, cross-depth top-level vs nested,
    //    and authored stable_id colliding with a PathFallback canonical path).
    {
        auto* world = Object::New<Node3D>();
        world->SetName("NameMismatchWorld");
        auto* table_a = Object::New<Node3D>();
        table_a->SetName("TableA");
        table_a->SetStableId("shared_prop");
        world->AddChild(table_a);
        auto* crate_b = Object::New<Node3D>();
        crate_b->SetName("CrateB");
        crate_b->SetStableId("shared_prop");
        world->AddChild(crate_b);

        FlattenedExportReport report;
        EXPECT_FALSE(PackedScene::ExportFlattenedSnapshot(world, existing_snap_path, &report));
        EXPECT_TRUE(report.HasIdentityConflicts());
        ASSERT_EQ(report.identity_conflicts.size(), 1u);
        EXPECT_EQ(report.identity_conflicts[0].stable_key, "shared_prop");
        EXPECT_EQ(report.identity_conflicts[0].first_node_path, "/NameMismatchWorld/TableA");
        EXPECT_EQ(report.identity_conflicts[0].second_node_path, "/NameMismatchWorld/CrateB");
        EXPECT_NE(report.error.find("shared_prop"), std::string::npos) << report.error;
        EXPECT_NE(report.error.find("/NameMismatchWorld/TableA"), std::string::npos) << report.error;
        EXPECT_NE(report.error.find("/NameMismatchWorld/CrateB"), std::string::npos) << report.error;
        EXPECT_EQ(read_bytes(existing_snap_path), sentinel);
        Object::Delete(world);
    }
    {
        auto* world = Object::New<Node3D>();
        world->SetName("CrossDepthWorld");
        auto* manual_sensor = Object::New<Camera3D>();
        manual_sensor->SetName("ManualSensor");
        manual_sensor->SetStableId("wrist_cam");
        world->AddChild(manual_sensor);
        Node* arm = arm_scene->Instantiate();
        arm->SetName("Arm");
        arm->SetSceneInstance(arm_scene);
        world->AddChild(arm);

        FlattenedExportReport report;
        EXPECT_FALSE(PackedScene::ExportFlattenedSnapshot(world, existing_snap_path, &report));
        EXPECT_TRUE(report.HasIdentityConflicts());
        ASSERT_EQ(report.identity_conflicts.size(), 1u);
        EXPECT_EQ(report.identity_conflicts[0].stable_key, "wrist_cam");
        EXPECT_EQ(report.identity_conflicts[0].first_node_path, "/CrossDepthWorld/ManualSensor");
        EXPECT_EQ(report.identity_conflicts[0].second_node_path, "/CrossDepthWorld/Arm/Gripper/Cam");
        EXPECT_EQ(read_bytes(existing_snap_path), sentinel);
        Object::Delete(world);
    }
    {
        auto* world = Object::New<Node3D>();
        world->SetName("FallbackKeyWorld");
        auto* plain_box = Object::New<Node3D>();
        plain_box->SetName("PlainBox");
        world->AddChild(plain_box);
        auto* alias_node = Object::New<Node3D>();
        alias_node->SetName("AliasNode");
        alias_node->SetStableId("/FallbackKeyWorld/PlainBox");
        world->AddChild(alias_node);

        FlattenedExportReport report;
        EXPECT_FALSE(PackedScene::ExportFlattenedSnapshot(world, existing_snap_path, &report));
        EXPECT_TRUE(report.HasIdentityConflicts());
        ASSERT_EQ(report.identity_conflicts.size(), 1u);
        EXPECT_EQ(report.identity_conflicts[0].stable_key, "/FallbackKeyWorld/PlainBox");
        EXPECT_EQ(report.identity_conflicts[0].first_node_path, "/FallbackKeyWorld/PlainBox");
        EXPECT_EQ(report.identity_conflicts[0].second_node_path, "/FallbackKeyWorld/AliasNode");
        EXPECT_EQ(read_bytes(existing_snap_path), sentinel);
        Object::Delete(world);
    }
}

TEST_F(TestResourceFormatScene, s47a2_export_flattened_snapshot_valid_multi_instance_preserves_references_and_identities) {
    using namespace gobot;

    const std::filesystem::path dir =
            std::filesystem::path(project_settings.GetProjectPath()) / "s47a2_valid_multi_tests";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    struct DirCleanup {
        std::filesystem::path path;
        ~DirCleanup() {
            std::error_code cleanup_ec;
            std::filesystem::remove_all(path, cleanup_ec);
        }
    } cleanup{dir};

    const std::string tool_path = "res://s47a2_valid_multi_tests/gripper_tool.jscn";
    const std::string plain_box_path = "res://s47a2_valid_multi_tests/plain_box.jscn";
    const std::string distinct_prop_path = "res://s47a2_valid_multi_tests/distinct_prop.jscn";
    const std::string snap_overrides_path = "res://s47a2_valid_multi_tests/dual_tool_unique_overrides_flat.jscn";
    const std::string snap_distinct_path = "res://s47a2_valid_multi_tests/distinct_modules_flat.jscn";
    const std::string snap_fallback_path = "res://s47a2_valid_multi_tests/plain_multi_flat.jscn";

    // Build reusable GripperTool module (Robot3D sub-assembly) with links, actuated + mimic joints, and attachment pad.
    {
        auto* tool = Object::New<Robot3D>();
        tool->SetName("GripperTool");
        tool->SetMode(RobotMode::Assembly);

        auto* palm = Object::New<Link3D>();
        palm->SetName("palm");
        palm->SetStableId("palm");
        palm->SetHasInertial(true);
        palm->SetMass(static_cast<RealType>(0.4));
        palm->SetInertiaDiagonal(Vector3(0.002, 0.002, 0.002));
        tool->AddChild(palm);

        auto* pad = Object::New<AttachmentPad3D>();
        pad->SetName("suction_pad");
        pad->SetStableId("suction_pad");
        pad->SetPosition(Vector3(0.0, 0.0, -0.02));
        palm->AddChild(pad);

        auto* jaw_j = Object::New<Joint3D>();
        jaw_j->SetName("jaw_joint");
        jaw_j->SetStableId("jaw_joint");
        jaw_j->SetJointType(JointType::Revolute);
        jaw_j->SetParentLink("palm");
        jaw_j->SetChildLink("jaw_link");
        jaw_j->SetAxis(Vector3(1.0, 0.0, 0.0));
        jaw_j->SetLowerLimit(static_cast<RealType>(0.0));
        jaw_j->SetUpperLimit(static_cast<RealType>(1.5));
        jaw_j->SetInitialPosition(static_cast<RealType>(0.35));
        palm->AddChild(jaw_j);

        auto* jaw_l = Object::New<Link3D>();
        jaw_l->SetName("jaw_link");
        jaw_l->SetStableId("jaw_link");
        jaw_l->SetHasInertial(true);
        jaw_l->SetMass(static_cast<RealType>(0.1));
        jaw_l->SetInertiaDiagonal(Vector3(0.0004, 0.0004, 0.0004));
        jaw_j->AddChild(jaw_l);

        auto* mimic_j = Object::New<Joint3D>();
        mimic_j->SetName("mimic_joint");
        mimic_j->SetStableId("mimic_joint");
        mimic_j->SetJointType(JointType::Revolute);
        mimic_j->SetParentLink("palm");
        mimic_j->SetChildLink("mimic_link");
        mimic_j->SetMimicJoint("jaw_joint");
        mimic_j->SetMimicMultiplier(static_cast<RealType>(-1.0));
        mimic_j->SetAxis(Vector3(1.0, 0.0, 0.0));
        mimic_j->SetLowerLimit(static_cast<RealType>(-1.5));
        mimic_j->SetUpperLimit(static_cast<RealType>(0.0));
        palm->AddChild(mimic_j);

        auto* mimic_l = Object::New<Link3D>();
        mimic_l->SetName("mimic_link");
        mimic_l->SetStableId("mimic_link");
        mimic_l->SetHasInertial(true);
        mimic_l->SetMass(static_cast<RealType>(0.1));
        mimic_l->SetInertiaDiagonal(Vector3(0.0004, 0.0004, 0.0004));
        mimic_j->AddChild(mimic_l);

        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(tool));
        ASSERT_TRUE(ResourceSaver::Save(packed, tool_path));
        Object::Delete(tool);
    }
    Ref<PackedScene> tool_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(tool_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(tool_scene.IsValid());

    // Subcase A: Dual instances of the SAME module with explicit unique per-instance stable_id overrides.
    {
        auto* world = Object::New<Node3D>();
        world->SetName("DualWorkcell");
        world->SetStableId("dual_workcell");

        auto* bot = Object::New<Robot3D>();
        bot->SetName("dual_bot");
        bot->SetStableId("dual_bot");
        world->AddChild(bot);

        auto* base = Object::New<Link3D>();
        base->SetName("base_link");
        base->SetStableId("base_link");
        base->SetHasInertial(true);
        base->SetMass(static_cast<RealType>(5.0));
        base->SetInertiaDiagonal(Vector3(0.08, 0.08, 0.08));
        bot->AddChild(base);

        auto mount_unique_tool = [&](const std::string& side, RealType y_offset) {
            auto* mount = Object::New<Joint3D>();
            mount->SetName(side + "_mount");
            mount->SetStableId(side + "_mount");
            mount->SetJointType(JointType::Fixed);
            mount->SetParentLink("base_link");
            mount->SetChildLink("palm");
            mount->SetPosition(Vector3(0.25, y_offset, 0.50));
            base->AddChild(mount);

            Node* inst = tool_scene->Instantiate();
            ASSERT_NE(inst, nullptr);
            inst->SetName(side + "_tool");
            inst->SetSceneInstance(tool_scene);
            mount->AddChild(inst);

            auto override_id = [&](const std::string& rel, const std::string& new_id) {
                Node* target = (rel == ".") ? inst : inst->GetNodeOrNull(NodePath(rel));
                ASSERT_NE(target, nullptr) << rel;
                target->SetStableId(new_id);
                ASSERT_TRUE(inst->SetPropertyOverride(NodePath(rel), "stable_id", Variant(new_id)));
            };
            override_id(".", side + "_tool");
            override_id("palm", side + "_palm");
            override_id("palm/suction_pad", side + "_suction_pad");
            override_id("palm/jaw_joint", side + "_jaw_joint");
            override_id("palm/jaw_joint/jaw_link", side + "_jaw_link");
            override_id("palm/mimic_joint", side + "_mimic_joint");
            override_id("palm/mimic_joint/mimic_link", side + "_mimic_link");
        };
        mount_unique_tool("left", static_cast<RealType>(0.25));
        mount_unique_tool("right", static_cast<RealType>(-0.25));

        std::unordered_map<std::string, ResolvedStableIdentity> expected_ids;
        std::unordered_map<std::string, std::string> expected_authored;
        auto collect_expected = [&](const Node* node, auto&& self_ref) -> void {
            const std::string path = CanonicalScenePath(node, world);
            expected_ids.emplace(path, ResolveNodeStableIdentity(node, world));
            expected_authored.emplace(path, node->GetStableId());
            for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
                self_ref(node->GetChild(static_cast<int>(i)), self_ref);
            }
        };
        collect_expected(world, collect_expected);

        FlattenedExportReport report;
        ASSERT_TRUE(PackedScene::ExportFlattenedSnapshot(world, snap_overrides_path, &report)) << report.error;
        EXPECT_FALSE(report.HasIdentityConflicts());
        EXPECT_TRUE(report.error.empty());
        EXPECT_EQ(report.flattened_instance_count, 2u);

        const Json snap_json = LoadJsonFile(project_settings.GlobalizePath(snap_overrides_path));
        for (const Json& node_json : snap_json.at("__NODES__")) {
            EXPECT_FALSE(node_json.contains("instance"));
            EXPECT_FALSE(node_json.contains("overrides"));
            EXPECT_FALSE(node_json.contains("parent_subpath"));
        }

        Ref<PackedScene> reloaded_scene = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(snap_overrides_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(reloaded_scene.IsValid());
        Node* flat_root = reloaded_scene->Instantiate();
        ASSERT_NE(flat_root, nullptr);

        // Every node's authored stable_id AND resolved identity (key, hash, source) must match bit-for-bit.
        std::size_t verified_count = 0;
        auto verify_reloaded = [&](const Node* node, auto&& self_ref) -> void {
            const std::string path = CanonicalScenePath(node, flat_root);
            ASSERT_TRUE(expected_ids.contains(path)) << path;
            const ResolvedStableIdentity got = ResolveNodeStableIdentity(node, flat_root);
            const ResolvedStableIdentity& want = expected_ids.at(path);
            EXPECT_EQ(node->GetStableId(), expected_authored.at(path)) << path;
            EXPECT_EQ(got.stable_key, want.stable_key) << path;
            EXPECT_EQ(got.stable_id, want.stable_id) << path;
            EXPECT_EQ(got.source, want.source) << path;
            ++verified_count;
            for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
                self_ref(node->GetChild(static_cast<int>(i)), self_ref);
            }
        };
        verify_reloaded(flat_root, verify_reloaded);
        EXPECT_EQ(verified_count, expected_ids.size());

        // Verify joint references & parameters survived flattening and reload intact.
        for (const std::string& side : {"left", "right"}) {
            auto* mount = Object::PointerCastTo<Joint3D>(
                    flat_root->GetNodeOrNull(NodePath("dual_bot/base_link/" + side + "_mount")));
            auto* jaw = Object::PointerCastTo<Joint3D>(
                    flat_root->GetNodeOrNull(NodePath("dual_bot/base_link/" + side + "_mount/" + side + "_tool/palm/jaw_joint")));
            auto* mimic = Object::PointerCastTo<Joint3D>(
                    flat_root->GetNodeOrNull(NodePath("dual_bot/base_link/" + side + "_mount/" + side + "_tool/palm/mimic_joint")));
            ASSERT_NE(mount, nullptr);
            ASSERT_NE(jaw, nullptr);
            ASSERT_NE(mimic, nullptr);
            EXPECT_EQ(mount->GetParentLink(), "base_link");
            EXPECT_EQ(mount->GetChildLink(), "palm");
            EXPECT_EQ(jaw->GetParentLink(), "palm");
            EXPECT_EQ(jaw->GetChildLink(), "jaw_link");
            EXPECT_NEAR(static_cast<double>(jaw->GetInitialPosition()), 0.35, 1e-6);
            EXPECT_EQ(mimic->GetParentLink(), "palm");
            EXPECT_EQ(mimic->GetChildLink(), "mimic_link");
            EXPECT_EQ(mimic->GetMimicJoint(), "jaw_joint");
        }

        // Reloaded flattened scene must compile in PhysicsSceneCompiler and extract in SceneDescriptor cleanly!
        CompiledPhysicsScene compiled;
        std::string compile_err;
        ASSERT_TRUE(PhysicsSceneCompiler::Compile(flat_root, &compiled, &compile_err)) << compile_err;
        ASSERT_EQ(compiled.snapshot.robots.size(), 1u);
        EXPECT_EQ(compiled.snapshot.robots[0].attachment_pads.size(), 2u);

        ReadOnlySceneExportOptions extract_opts;
        extract_opts.require_double_precision = ReadOnlySceneExtractor::IsDoublePrecisionBuild();
        extract_opts.require_authored_stable_ids = true;
        extract_opts.fail_on_unresolved_overrides = true;
        const ReadOnlySceneExportResult extracted =
                ReadOnlySceneExtractor::Extract(flat_root, snap_overrides_path, extract_opts);
        ASSERT_TRUE(extracted.ok) << extracted.error;
        ASSERT_EQ(extracted.descriptor.robots.size(), 1u);
        EXPECT_EQ(extracted.descriptor.robots[0].attachment_pads.size(), 2u);

        Object::Delete(flat_root);
        Object::Delete(world);
    }

    // Subcase B: Multiple instances of DIFFERENT modules with globally unique authored stable_ids.
    {
        auto* prop = Object::New<Node3D>();
        prop->SetName("TableProp");
        prop->SetStableId("table_prop");
        auto* top = Object::New<Node3D>();
        top->SetName("top");
        top->SetStableId("table_top");
        prop->AddChild(top);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(prop));
        ASSERT_TRUE(ResourceSaver::Save(packed, distinct_prop_path));
        Object::Delete(prop);
    }
    Ref<PackedScene> prop_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(distinct_prop_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(prop_scene.IsValid());
    {
        auto* world = Object::New<Node3D>();
        world->SetName("DistinctWorld");
        Node* t_inst = tool_scene->Instantiate();
        t_inst->SetName("SingleTool");
        t_inst->SetSceneInstance(tool_scene);
        t_inst->SetStableId("single_tool");
        ASSERT_TRUE(t_inst->SetPropertyOverride(NodePath("."), "stable_id", Variant(std::string("single_tool"))));
        world->AddChild(t_inst);
        Node* p_inst = prop_scene->Instantiate();
        p_inst->SetName("TableProp");
        p_inst->SetSceneInstance(prop_scene);
        world->AddChild(p_inst);

        FlattenedExportReport report;
        ASSERT_TRUE(PackedScene::ExportFlattenedSnapshot(world, snap_distinct_path, &report)) << report.error;
        EXPECT_FALSE(report.HasIdentityConflicts());
        EXPECT_EQ(report.flattened_instance_count, 2u);

        Ref<PackedScene> reloaded = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(snap_distinct_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(reloaded.IsValid());
        Node* flat_root = reloaded->Instantiate();
        ASSERT_NE(flat_root, nullptr);
        EXPECT_EQ(flat_root->GetNodeOrNull(NodePath("SingleTool/palm"))->GetStableId(), "palm");
        EXPECT_EQ(flat_root->GetNodeOrNull(NodePath("TableProp/top"))->GetStableId(), "table_top");
        Object::Delete(flat_root);
        Object::Delete(world);
    }

    // Subcase C: Multiple instances of the SAME module with no authored stable_ids (pure PathFallback).
    {
        auto* box = Object::New<Node3D>();
        box->SetName("PlainBox");
        auto* mesh = Object::New<MeshInstance3D>();
        mesh->SetName("Body");
        box->AddChild(mesh);
        auto packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(box));
        ASSERT_TRUE(ResourceSaver::Save(packed, plain_box_path));
        Object::Delete(box);
    }
    Ref<PackedScene> plain_box_scene = dynamic_pointer_cast<PackedScene>(
            ResourceLoader::Load(plain_box_path, "PackedScene", ResourceFormatLoader::CacheMode::Replace));
    ASSERT_TRUE(plain_box_scene.IsValid());
    {
        auto* world = Object::New<Node3D>();
        world->SetName("FallbackMultiWorld");
        Node* box_a = plain_box_scene->Instantiate();
        box_a->SetName("BoxA");
        box_a->SetSceneInstance(plain_box_scene);
        world->AddChild(box_a);
        Node* box_b = plain_box_scene->Instantiate();
        box_b->SetName("BoxB");
        box_b->SetSceneInstance(plain_box_scene);
        world->AddChild(box_b);

        const ResolvedStableIdentity pre_a = ResolveNodeStableIdentity(world->GetNodeOrNull(NodePath("BoxA/Body")), world);
        const ResolvedStableIdentity pre_b = ResolveNodeStableIdentity(world->GetNodeOrNull(NodePath("BoxB/Body")), world);
        EXPECT_NE(pre_a.stable_id, pre_b.stable_id);

        FlattenedExportReport report;
        ASSERT_TRUE(PackedScene::ExportFlattenedSnapshot(world, snap_fallback_path, &report)) << report.error;
        EXPECT_FALSE(report.HasIdentityConflicts());
        EXPECT_EQ(report.flattened_instance_count, 2u);

        Ref<PackedScene> reloaded = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load(snap_fallback_path, "PackedScene", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(reloaded.IsValid());
        Node* flat_root = reloaded->Instantiate();
        ASSERT_NE(flat_root, nullptr);
        const ResolvedStableIdentity post_a = ResolveNodeStableIdentity(flat_root->GetNodeOrNull(NodePath("BoxA/Body")), flat_root);
        const ResolvedStableIdentity post_b = ResolveNodeStableIdentity(flat_root->GetNodeOrNull(NodePath("BoxB/Body")), flat_root);
        EXPECT_EQ(post_a.stable_id, pre_a.stable_id);
        EXPECT_EQ(post_a.stable_key, pre_a.stable_key);
        EXPECT_EQ(post_b.stable_id, pre_b.stable_id);
        EXPECT_EQ(post_b.stable_key, pre_b.stable_key);
        Object::Delete(flat_root);
        Object::Delete(world);
    }
}
