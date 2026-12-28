#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

#include <gobot/core/config/project_setting.hpp>
#include <gobot/core/io/resource_format_mesh.hpp>
#include <gobot/core/io/resource_format_mjcf.hpp>
#include <gobot/core/io/resource_format_scene.hpp>
#include <gobot/core/io/resource_import_files.hpp>
#include <gobot/core/io/resource_loader.hpp>
#include <gobot/core/io/resource_saver.hpp>
#include <gobot/physics/physics_server.hpp>
#include <gobot/physics/physics_scene_compiler.hpp>
#include <gobot/core/io/resource_format_urdf.hpp>
#include <gobot/scene/camera_3d.hpp>
#include <gobot/scene/collision_shape_3d.hpp>
#include <gobot/scene/joint_3d.hpp>
#include <gobot/scene/link_3d.hpp>
#include <gobot/scene/mesh_instance_3d.hpp>
#include <gobot/scene/resources/capsule_shape_3d.hpp>
#include <gobot/scene/resources/cylinder_shape_3d.hpp>
#include <gobot/scene/resources/array_mesh.hpp>
#include <gobot/scene/resources/convex_mesh_shape_3d.hpp>
#include <gobot/scene/resources/plane_shape_3d.hpp>
#include <gobot/scene/resources/physics_material_3d.hpp>
#include <gobot/scene/resources/primitive_mesh.hpp>
#include <gobot/scene/resources/material.hpp>
#include <gobot/scene/resources/packed_scene.hpp>
#include <gobot/scene/robot_3d.hpp>
#include <gobot/scene/sensor_3d.hpp>

#ifdef GOBOT_HAS_MUJOCO
#include <mujoco/mujoco.h>
#endif

namespace {

gobot::Node* FindNodeByName(gobot::Node* node, const std::string& name) {
    if (node == nullptr) {
        return nullptr;
    }
    if (node->GetName() == name) {
        return node;
    }

    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        if (auto* found = FindNodeByName(node->GetChild(static_cast<int>(i)), name)) {
            return found;
        }
    }
    return nullptr;
}

std::vector<double> ParseXmlElementNumericAttr(const std::string& xml,
                                               const std::string& element_marker,
                                               const std::string& attr_name) {
    const std::size_t marker_pos = xml.find(element_marker);
    if (marker_pos == std::string::npos) {
        return {};
    }
    const std::size_t tag_start = xml.rfind('<', marker_pos);
    const std::size_t tag_end = xml.find('>', marker_pos);
    if (tag_start == std::string::npos || tag_end == std::string::npos) {
        return {};
    }
    const std::string tag = xml.substr(tag_start, tag_end - tag_start + 1);
    const std::string needle = " " + attr_name + "=\"";
    const std::size_t attr_pos = tag.find(needle);
    if (attr_pos == std::string::npos) {
        return {};
    }
    const std::size_t val_start = attr_pos + needle.size();
    const std::size_t val_end = tag.find('"', val_start);
    if (val_end == std::string::npos) {
        return {};
    }
    std::istringstream iss(tag.substr(val_start, val_end - val_start));
    std::vector<double> values;
    double value = 0.0;
    while (iss >> value) {
        values.push_back(value);
    }
    return values;
}

template <typename T>
T* FindFirstNodeOfType(gobot::Node* node) {
    if (node == nullptr) {
        return nullptr;
    }
    if (auto* typed_node = gobot::Object::PointerCastTo<T>(node)) {
        return typed_node;
    }

    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        if (auto* found = FindFirstNodeOfType<T>(node->GetChild(static_cast<int>(i)))) {
            return found;
        }
    }
    return nullptr;
}

gobot::Affine3 ComputeTransformFromRoot(const gobot::Node3D* node) {
    if (node == nullptr) {
        return gobot::Affine3::Identity();
    }

    gobot::Affine3 transform = node->GetTransform();
    const gobot::Node* parent = node->GetParent();
    while (parent != nullptr) {
        if (auto* parent_3d = gobot::Object::PointerCastTo<gobot::Node3D>(parent)) {
            transform = parent_3d->GetTransform() * transform;
        }
        parent = parent->GetParent();
    }
    return transform;
}

} // namespace

TEST(TestResourceFormatMJCF, preserves_mesh_collision_and_position_drive_damping) {
    if (!gobot::ResourceFormatLoaderMJCF::IsMuJoCoAvailable()) {
        GTEST_SKIP() << "MuJoCo support is not enabled.";
    }
    const auto path = std::filesystem::temp_directory_path() / "gobot_mjcf_contact_mesh.xml";
    {
        std::ofstream file(path);
        file << R"(<mujoco model="mesh_contact_bot">
  <compiler angle="radian"/>
  <asset><mesh name="tetra" scale="2 3 4"
    vertex="0 0 0  1 0 0  0 1 0  0 0 1"
    face="0 2 1  0 1 3  0 3 2  1 2 3"/></asset>
  <worldbody><geom name="ground" type="plane" size="0 0 0.05"/>
  <body name="base" pos="1 2 3">
    <joint name="hinge" type="hinge" axis="0 1 0"/>
    <geom name="contact_mesh" type="mesh" mesh="tetra" pos="0.5 0 0" contype="2" conaffinity="4" priority="1"/>
    <body name="sensor_frame" pos="0.1 0.2 0.3"/>
  </body></worldbody>
  <actuator><position joint="hinge" kp="40" kv="2.5" forcerange="-88 88"/></actuator>
</mujoco>)";
    }
    auto loader = gobot::MakeRef<gobot::ResourceFormatLoaderMJCF>();
    auto packed = gobot::dynamic_pointer_cast<gobot::PackedScene>(loader->Load(path.string()));
    ASSERT_TRUE(packed.IsValid());
    auto* root = packed->Instantiate();
    ASSERT_NE(root, nullptr);
    auto* joint = gobot::Object::PointerCastTo<gobot::Joint3D>(FindNodeByName(root, "hinge"));
    ASSERT_NE(joint, nullptr);
    EXPECT_NEAR(joint->GetDriveStiffness(), 40.0, 1.e-6);
    EXPECT_NEAR(joint->GetDriveDamping(), 2.5, 1.e-6);
    auto* fixed = gobot::Object::PointerCastTo<gobot::Joint3D>(FindNodeByName(root, "sensor_frame_fixed_joint"));
    ASSERT_NE(fixed, nullptr);
    EXPECT_EQ(fixed->GetJointType(), gobot::JointType::Fixed);
    EXPECT_EQ(fixed->GetParentLink(), "base");
    EXPECT_EQ(fixed->GetChildLink(), "sensor_frame");
    auto* ground = gobot::Object::PointerCastTo<gobot::CollisionShape3D>(FindNodeByName(root, "ground"));
    ASSERT_NE(ground, nullptr);
    EXPECT_TRUE(gobot::dynamic_pointer_cast<gobot::PlaneShape3D>(ground->GetShape()).IsValid());
    auto* collision = gobot::Object::PointerCastTo<gobot::CollisionShape3D>(FindNodeByName(root, "contact_mesh"));
    ASSERT_NE(collision, nullptr);
    EXPECT_EQ(collision->GetCollisionLayer(), 2u);
    EXPECT_EQ(collision->GetCollisionMask(), 4u);
    EXPECT_EQ(collision->GetPhysicsMaterial()->GetContactFrictionMode(), "sliding");
    EXPECT_EQ(collision->GetPhysicsMaterial()->GetContactPriority(), 1);
    auto shape = gobot::dynamic_pointer_cast<gobot::ConvexMeshShape3D>(collision->GetShape());
    ASSERT_TRUE(shape.IsValid());
    auto mesh = gobot::dynamic_pointer_cast<gobot::ArrayMesh>(shape->GetMesh());
    ASSERT_TRUE(mesh.IsValid());
    ASSERT_EQ(mesh->GetVertices().size(), 4u);
    EXPECT_EQ(mesh->GetIndices().size(), 12u);
    const auto transform = ComputeTransformFromRoot(collision);
    const std::vector<gobot::Vector3> expected{{1.5, 2, 3}, {3.5, 2, 3}, {1.5, 5, 3}, {1.5, 2, 7}};
    for (const auto& point : expected) {
        EXPECT_TRUE(std::any_of(mesh->GetVertices().begin(), mesh->GetVertices().end(),
                               [&](const auto& v) { return (transform * v).isApprox(point, 2.e-6); }));
    }
    auto roundtrip = gobot::MakeRef<gobot::PackedScene>();
    EXPECT_TRUE(roundtrip->Pack(root));
    auto* clone = roundtrip->Instantiate();
    ASSERT_NE(clone, nullptr);
    auto* cloned = gobot::Object::PointerCastTo<gobot::CollisionShape3D>(FindNodeByName(clone, "contact_mesh"));
    ASSERT_NE(cloned, nullptr);
    EXPECT_EQ(cloned->GetPhysicsMaterial()->GetContactPriority(), 1);
    EXPECT_TRUE(gobot::dynamic_pointer_cast<gobot::ConvexMeshShape3D>(cloned->GetShape()).IsValid());
    gobot::CompiledPhysicsScene compiled;
    gobot::PhysicsSceneArtifact artifact;
    std::string error;
    ASSERT_TRUE(gobot::PhysicsSceneCompiler::Compile(clone, &compiled, &error)) << error;
    ASSERT_TRUE(gobot::PhysicsServer::CompileSceneArtifact(
            gobot::PhysicsBackendType::MuJoCoCpu, compiled.snapshot, {}, &artifact, &error)) << error;
    EXPECT_NE(artifact.content.find("type=\"plane\""), std::string::npos);
    EXPECT_NE(artifact.content.find("priority=\"1\""), std::string::npos);
    gobot::Object::Delete(root);
    gobot::Object::Delete(clone);
    std::filesystem::remove(path);
}

TEST(TestResourceFormatMJCF, recognizes_mjcf_xml_for_packed_scene) {
    const std::filesystem::path fixture_path =
            std::filesystem::current_path() / "tests/fixtures/mjcf/simple_robot.xml";

    gobot::Ref<gobot::ResourceFormatLoaderMJCF> loader = gobot::MakeRef<gobot::ResourceFormatLoaderMJCF>();

    std::vector<std::string> extensions;
    loader->GetRecognizedExtensionsForType("PackedScene", &extensions);

    EXPECT_NE(std::find(extensions.begin(), extensions.end(), "mjcf"), extensions.end());
    EXPECT_NE(std::find(extensions.begin(), extensions.end(), "xml"), extensions.end());
    EXPECT_TRUE(loader->RecognizePath(fixture_path.string(), "PackedScene"));
    EXPECT_TRUE(loader->HandlesType("PackedScene"));

    gobot::Ref<gobot::ResourceFormatLoaderURDF> urdf_loader = gobot::MakeRef<gobot::ResourceFormatLoaderURDF>();
    EXPECT_FALSE(urdf_loader->RecognizePath(fixture_path.string(), "PackedScene"));
}

TEST(TestResourceFormatMJCF, imports_bodies_joints_and_collision_geoms_as_scene_tree) {
    if (!gobot::ResourceFormatLoaderMJCF::IsMuJoCoAvailable()) {
        GTEST_SKIP() << "MuJoCo support is not enabled.";
    }

    const std::filesystem::path fixture_path =
            std::filesystem::current_path() / "tests/fixtures/mjcf/simple_robot.xml";
    const std::string path = fixture_path.string();

    gobot::Ref<gobot::ResourceFormatLoaderMJCF> loader = gobot::MakeRef<gobot::ResourceFormatLoaderMJCF>();
    gobot::Ref<gobot::Resource> resource = loader->Load(path);
    ASSERT_TRUE(resource.IsValid());

    gobot::Ref<gobot::PackedScene> packed_scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(resource);
    ASSERT_TRUE(packed_scene.IsValid());

    gobot::Node* root_node = packed_scene->Instantiate();
    ASSERT_NE(root_node, nullptr);

    auto* robot = gobot::Object::PointerCastTo<gobot::Robot3D>(root_node);
    ASSERT_NE(robot, nullptr);
    EXPECT_EQ(robot->GetName(), "mjcf_test_bot");
    EXPECT_EQ(robot->GetSourcePath(), path);

    auto* cart = gobot::Object::PointerCastTo<gobot::Link3D>(FindNodeByName(robot, "cart"));
    ASSERT_NE(cart, nullptr);
    EXPECT_TRUE(cart->GetPosition().isApprox(gobot::Vector3(0.0, 0.0, 0.5), CMP_EPSILON));

    auto* hinge = gobot::Object::PointerCastTo<gobot::Joint3D>(FindNodeByName(robot, "hinge"));
    ASSERT_NE(hinge, nullptr);
    EXPECT_EQ(hinge->GetJointType(), gobot::JointType::Revolute);
    EXPECT_EQ(hinge->GetParentLink(), "cart");
    EXPECT_EQ(hinge->GetChildLink(), "pole");
    EXPECT_TRUE(hinge->GetAxis().isApprox(gobot::Vector3::UnitY(), CMP_EPSILON));
    EXPECT_NEAR(hinge->GetLowerLimit(), -1.57, 1.0e-6);
    EXPECT_NEAR(hinge->GetUpperLimit(), 1.57, 1.0e-6);
    EXPECT_NEAR(hinge->GetEffortLimit(), 5.0, 1.0e-6);

    auto* pole = gobot::Object::PointerCastTo<gobot::Link3D>(FindNodeByName(robot, "pole"));
    ASSERT_NE(pole, nullptr);
    EXPECT_EQ(pole->GetParent(), hinge);

    auto* pole_collision =
            gobot::Object::PointerCastTo<gobot::CollisionShape3D>(FindNodeByName(robot, "pole_collision"));
    ASSERT_NE(pole_collision, nullptr);
    gobot::Ref<gobot::CylinderShape3D> cylinder =
            gobot::dynamic_pointer_cast<gobot::CylinderShape3D>(pole_collision->GetShape());
    ASSERT_TRUE(cylinder.IsValid());
    EXPECT_NEAR(cylinder->GetRadius(), 0.02, 1.0e-6);
    EXPECT_NEAR(cylinder->GetHeight(), 1.0, 1.0e-6);
    EXPECT_FALSE(pole_collision->IsVisible());

    EXPECT_EQ(FindNodeByName(robot, "hinge_motor"), nullptr);

    gobot::Object::Delete(root_node);
}

TEST(TestResourceFormatMJCF, imports_body_inertial_orientation) {
    if (!gobot::ResourceFormatLoaderMJCF::IsMuJoCoAvailable()) {
        GTEST_SKIP() << "MuJoCo support is not enabled.";
    }

    const std::filesystem::path fixture_path =
            std::filesystem::temp_directory_path() / "gobot_mjcf_inertial_orientation.xml";
    {
        std::ofstream file(fixture_path);
        file << R"(<mujoco model="inertial_orientation_bot">
  <worldbody>
    <body name="base">
      <inertial pos="0.1 0.2 0.3" quat="0.5 0.5 -0.5 0.5" mass="2.0" diaginertia="1 2 3"/>
      <geom name="base_collision" type="sphere" size="0.05" friction="0.6 0.01 0.001"/>
    </body>
  </worldbody>
</mujoco>
)";
    }

    gobot::Ref<gobot::ResourceFormatLoaderMJCF> loader = gobot::MakeRef<gobot::ResourceFormatLoaderMJCF>();
    gobot::Ref<gobot::PackedScene> packed_scene =
            gobot::dynamic_pointer_cast<gobot::PackedScene>(loader->Load(fixture_path.string()));
    ASSERT_TRUE(packed_scene.IsValid());

    gobot::Node* root_node = packed_scene->Instantiate();
    ASSERT_NE(root_node, nullptr);

    auto* base = gobot::Object::PointerCastTo<gobot::Link3D>(FindNodeByName(root_node, "base"));
    ASSERT_NE(base, nullptr);
    EXPECT_TRUE(base->GetCenterOfMass().isApprox(gobot::Vector3(0.1, 0.2, 0.3), 1.0e-9));
    EXPECT_TRUE(base->GetInertiaOrientation().isApprox(gobot::Quaternion(0.5, 0.5, -0.5, 0.5), 1.0e-9));
    EXPECT_TRUE(base->GetInertiaDiagonal().isApprox(gobot::Vector3(1.0, 2.0, 3.0), 1.0e-9));

    auto* collision = gobot::Object::PointerCastTo<gobot::CollisionShape3D>(
            FindNodeByName(root_node, "base_collision"));
    ASSERT_NE(collision, nullptr);
    ASSERT_TRUE(collision->GetPhysicsMaterial().IsValid());
    EXPECT_NEAR(collision->GetPhysicsMaterial()->GetSlidingFriction(), 0.6, 1.0e-6);

    gobot::Object::Delete(root_node);
}

TEST(TestResourceFormatMJCF, preserves_non_commuting_body_quaternion) {
    if (!gobot::ResourceFormatLoaderMJCF::IsMuJoCoAvailable()) {
        GTEST_SKIP() << "MuJoCo support is not enabled.";
    }

    const std::filesystem::path fixture_path =
            std::filesystem::temp_directory_path() / "gobot_mjcf_body_quaternion.xml";
    {
        std::ofstream file(fixture_path);
        file << R"(<mujoco model="body_quaternion_bot">
  <worldbody>
    <body name="base" pos="0.1 -0.2 0.3" quat="1 2 3 4">
      <geom name="base_collision" type="box" size="0.05 0.04 0.03"/>
    </body>
  </worldbody>
</mujoco>
)";
    }

    gobot::Ref<gobot::ResourceFormatLoaderMJCF> loader =
            gobot::MakeRef<gobot::ResourceFormatLoaderMJCF>();
    gobot::Ref<gobot::PackedScene> packed_scene =
            gobot::dynamic_pointer_cast<gobot::PackedScene>(loader->Load(fixture_path.string()));
    ASSERT_TRUE(packed_scene.IsValid());

    gobot::Node* root_node = packed_scene->Instantiate();
    ASSERT_NE(root_node, nullptr);
    auto* base = gobot::Object::PointerCastTo<gobot::Link3D>(FindNodeByName(root_node, "base"));
    ASSERT_NE(base, nullptr);

    const gobot::RealType inverse_norm = static_cast<gobot::RealType>(1.0 / std::sqrt(30.0));
    const gobot::Quaternion expected(
            inverse_norm,
            2.0 * inverse_norm,
            3.0 * inverse_norm,
            4.0 * inverse_norm);
    EXPECT_TRUE(base->GetPosition().isApprox(gobot::Vector3(0.1, -0.2, 0.3), 1.0e-9));
    EXPECT_TRUE(base->GetRotationMatrix().isApprox(expected.toRotationMatrix(), 1.0e-6));

    gobot::Object::Delete(root_node);
}

TEST(TestResourceFormatMJCF, imports_mesh_geoms_as_visuals) {
    if (!gobot::ResourceFormatLoaderMJCF::IsMuJoCoAvailable()) {
        GTEST_SKIP() << "MuJoCo support is not enabled.";
    }

    const std::filesystem::path fixture_path =
            std::filesystem::temp_directory_path() / "gobot_mjcf_mesh_visual.xml";
    const std::filesystem::path mesh_path =
            std::filesystem::current_path() / "tests/fixtures/mesh/tetrahedron.obj";
    {
        std::ofstream file(fixture_path);
        file << R"(<mujoco model="mesh_visual_bot">
  <asset>
    <mesh name="tetrahedron" file=")" << mesh_path.string() << R"("/>
  </asset>
  <worldbody>
    <body name="base">
      <geom name="tetrahedron_visual" type="mesh" mesh="tetrahedron" rgba="0.25 0.5 0.75 1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
)";
    }

    auto shared_mesh = gobot::MakeRef<gobot::ArrayMesh>();
    shared_mesh->SetPath(mesh_path.string());
    gobot::Ref<gobot::ResourceFormatLoaderMJCF> loader = gobot::MakeRef<gobot::ResourceFormatLoaderMJCF>();
    gobot::Ref<gobot::Resource> resource = loader->Load(fixture_path.string());
    ASSERT_TRUE(resource.IsValid());

    gobot::Ref<gobot::PackedScene> packed_scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(resource);
    ASSERT_TRUE(packed_scene.IsValid());

    gobot::Node* root_node = packed_scene->Instantiate();
    ASSERT_NE(root_node, nullptr);

    auto* visual = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(
            FindNodeByName(root_node, "tetrahedron_visual"));
    ASSERT_NE(visual, nullptr);
    ASSERT_TRUE(visual->GetMesh().IsValid());
    EXPECT_EQ(visual->GetMesh()->GetPath(), mesh_path.lexically_normal().string());
    EXPECT_FALSE(visual->GetMeshMaterial().IsValid());
    const gobot::Vector3 position = visual->GetPosition();
    EXPECT_NEAR(position.x(), 0.0, 1.0e-9);
    EXPECT_NEAR(position.y(), 0.0, 1.0e-9);
    EXPECT_NEAR(position.z(), 0.0, 1.0e-9);
    EXPECT_TRUE(visual->GetRotationMatrix().isApprox(gobot::Matrix3::Identity(), 1.0e-9));
    EXPECT_TRUE(visual->GetScale().isApprox(gobot::Vector3::Ones(), 1.0e-9));
    EXPECT_FLOAT_EQ(visual->GetSurfaceColor().red(), 0.25f);
    EXPECT_FLOAT_EQ(visual->GetSurfaceColor().green(), 0.5f);
    EXPECT_FLOAT_EQ(visual->GetSurfaceColor().blue(), 0.75f);

    ASSERT_EQ(visual->GetMesh().Get(), shared_mesh.Get());
    auto shared_material = gobot::MakeRef<gobot::PBRMaterial3D>();
    shared_mesh->SetMaterial(shared_material);
    auto isolated = gobot::dynamic_pointer_cast<gobot::PackedScene>(
            loader->Load(fixture_path.string(), {}, gobot::ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(isolated.IsValid());
    auto* isolated_root = isolated->Instantiate();
    ASSERT_NE(isolated_root, nullptr);
    auto* isolated_visual = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(
            FindNodeByName(isolated_root, "tetrahedron_visual"));
    ASSERT_NE(isolated_visual, nullptr);
    ASSERT_TRUE(isolated_visual->GetMesh().IsValid());
    EXPECT_NE(isolated_visual->GetMesh().Get(), shared_mesh.Get());
    EXPECT_EQ(isolated_visual->GetMesh()->GetPath(), mesh_path.string());
    EXPECT_EQ(shared_mesh->GetMaterial().Get(), shared_material.Get());
    EXPECT_EQ(gobot::ResourceCache::GetRef(mesh_path.string()).Get(), shared_mesh.Get());
    gobot::Object::Delete(isolated_root);
    gobot::Object::Delete(root_node);
}

TEST(TestResourceFormatMJCF, imports_stand_keyframe_and_joint_anchor_transforms) {
    if (!gobot::ResourceFormatLoaderMJCF::IsMuJoCoAvailable()) {
        GTEST_SKIP() << "MuJoCo support is not enabled.";
    }

    const std::filesystem::path fixture_path =
            std::filesystem::temp_directory_path() / "gobot_mjcf_stand_joint_anchor.xml";
    {
        std::ofstream file(fixture_path);
        file << R"(<mujoco model="anchored_bot">
  <compiler angle="radian"/>
  <worldbody>
    <body name="trunk" pos="0 0 0.445">
      <freejoint name="floating_base_joint"/>
      <geom name="trunk_collision" type="box" size="0.05 0.04 0.03"/>
      <body name="hip" pos="0.2 0.1 0">
        <joint name="hip_joint" type="hinge" axis="1 0 0" range="-1 1" limited="true"/>
        <geom name="hip_collision" type="sphere" size="0.01"/>
      </body>
    </body>
  </worldbody>
  <keyframe>
    <key name="stand" qpos="0 0 0.27 1 0 0 0 0.5"/>
  </keyframe>
</mujoco>
)";
    }

    gobot::Ref<gobot::ResourceFormatLoaderMJCF> loader = gobot::MakeRef<gobot::ResourceFormatLoaderMJCF>();
    gobot::Ref<gobot::PackedScene> packed_scene =
            gobot::dynamic_pointer_cast<gobot::PackedScene>(loader->Load(fixture_path.string()));
    ASSERT_TRUE(packed_scene.IsValid());

    gobot::Node* root_node = packed_scene->Instantiate();
    ASSERT_NE(root_node, nullptr);

    auto* floating_joint =
            gobot::Object::PointerCastTo<gobot::Joint3D>(FindNodeByName(root_node, "floating_base_joint"));
    ASSERT_NE(floating_joint, nullptr);
    EXPECT_EQ(floating_joint->GetJointType(), gobot::JointType::Floating);
    EXPECT_TRUE(ComputeTransformFromRoot(floating_joint).translation().isApprox(
            gobot::Vector3(0.0, 0.0, 0.27), 1.0e-9));

    auto* trunk = gobot::Object::PointerCastTo<gobot::Link3D>(FindNodeByName(root_node, "trunk"));
    ASSERT_NE(trunk, nullptr);
    EXPECT_EQ(trunk->GetParent(), floating_joint);
    EXPECT_TRUE(trunk->GetPosition().isApprox(gobot::Vector3::Zero(), 1.0e-9));
    EXPECT_TRUE(ComputeTransformFromRoot(trunk).translation().isApprox(
            gobot::Vector3(0.0, 0.0, 0.27), 1.0e-9));

    auto* hip_joint = gobot::Object::PointerCastTo<gobot::Joint3D>(FindNodeByName(root_node, "hip_joint"));
    ASSERT_NE(hip_joint, nullptr);
    EXPECT_EQ(hip_joint->GetParent(), trunk);
    EXPECT_TRUE(hip_joint->GetPosition().isApprox(gobot::Vector3(0.2, 0.1, 0.0), 1.0e-9));
    EXPECT_TRUE(ComputeTransformFromRoot(hip_joint).translation().isApprox(
            gobot::Vector3(0.2, 0.1, 0.27), 1.0e-9));
    EXPECT_NEAR(hip_joint->GetJointPosition(), 0.5, 1.0e-9);

    auto* hip = gobot::Object::PointerCastTo<gobot::Link3D>(FindNodeByName(root_node, "hip"));
    ASSERT_NE(hip, nullptr);
    EXPECT_EQ(hip->GetParent(), hip_joint);
    EXPECT_TRUE(hip->GetPosition().isApprox(gobot::Vector3::Zero(), 1.0e-9));

    auto* hip_collision =
            gobot::Object::PointerCastTo<gobot::CollisionShape3D>(FindNodeByName(root_node, "hip_collision"));
    ASSERT_NE(hip_collision, nullptr);
    EXPECT_FALSE(hip_collision->IsVisible());

    gobot::Object::Delete(root_node);
}

TEST(TestResourceFormatMJCF, imports_named_material_rgba_for_mesh_visuals) {
    if (!gobot::ResourceFormatLoaderMJCF::IsMuJoCoAvailable()) {
        GTEST_SKIP() << "MuJoCo support is not enabled.";
    }

    const std::filesystem::path fixture_path =
            std::filesystem::temp_directory_path() / "gobot_mjcf_mesh_material.xml";
    const std::filesystem::path mesh_path =
            std::filesystem::current_path() / "tests/fixtures/mesh/tetrahedron.obj";
    {
        std::ofstream file(fixture_path);
        file << R"(<mujoco model="mesh_material_bot">
  <asset>
    <material name="dark" rgba="0.2 0.3 0.4 1" metallic="0.1" roughness="0.7" specular="0.6"/>
    <mesh name="tetrahedron" file=")" << mesh_path.string() << R"("/>
  </asset>
  <worldbody>
    <body name="base">
      <geom name="tetrahedron_visual" type="mesh" mesh="tetrahedron" material="dark" rgba="0.9 0.9 0.9 1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
)";
    }

    gobot::Ref<gobot::ResourceFormatLoaderMJCF> loader = gobot::MakeRef<gobot::ResourceFormatLoaderMJCF>();
    gobot::Ref<gobot::PackedScene> packed_scene =
            gobot::dynamic_pointer_cast<gobot::PackedScene>(loader->Load(fixture_path.string()));
    ASSERT_TRUE(packed_scene.IsValid());

    gobot::Node* root_node = packed_scene->Instantiate();
    ASSERT_NE(root_node, nullptr);

    auto* visual = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(
            FindNodeByName(root_node, "tetrahedron_visual"));
    ASSERT_NE(visual, nullptr);
    EXPECT_FALSE(visual->GetMeshMaterial().IsValid());
    EXPECT_FLOAT_EQ(visual->GetSurfaceColor().red(), 0.2f);
    EXPECT_FLOAT_EQ(visual->GetSurfaceColor().green(), 0.3f);
    EXPECT_FLOAT_EQ(visual->GetSurfaceColor().blue(), 0.4f);

    gobot::Ref<gobot::PBRMaterial3D> material =
            gobot::dynamic_pointer_cast<gobot::PBRMaterial3D>(visual->GetMaterial());
    ASSERT_TRUE(material.IsValid());
    EXPECT_FLOAT_EQ(material->GetAlbedo().red(), 0.2f);
    EXPECT_FLOAT_EQ(material->GetAlbedo().green(), 0.3f);
    EXPECT_FLOAT_EQ(material->GetAlbedo().blue(), 0.4f);
    EXPECT_FLOAT_EQ(material->GetMetallic(), 0.1f);
    EXPECT_FLOAT_EQ(material->GetRoughness(), 0.7f);
    EXPECT_FLOAT_EQ(material->GetSpecular(), 0.6f);

    gobot::Object::Delete(root_node);
}

TEST(TestResourceFormatMJCF, imports_capsule_contact_and_position_actuator_semantics) {
    if (!gobot::ResourceFormatLoaderMJCF::IsMuJoCoAvailable()) {
        GTEST_SKIP() << "MuJoCo support is not enabled.";
    }

    const std::filesystem::path fixture_path =
            std::filesystem::temp_directory_path() / "gobot_mjcf_core_semantics.xml";
    {
        std::ofstream file(fixture_path);
        file << R"(<mujoco model="semantic_bot">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="0 0 0.2">
      <body name="leg" pos="0 0 0">
        <joint name="knee" type="hinge" axis="0 1 0" limited="true" range="-2 -0.5"
               armature="0.01" frictionloss="0.2"/>
        <geom name="leg_capsule" type="capsule" fromto="0 0 0 0 0 -0.4" size="0.03"
              friction="0.8 0.02 0.003" contype="2" conaffinity="4" condim="4"
              solref="0.01 0.9" solimp="0.7 0.8 0.02 0.5 2" margin="0.001" gap="0.0002"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="knee_position" joint="knee" kp="40" ctrlrange="-2 -0.5" forcerange="-12 12"/>
  </actuator>
  <keyframe>
    <key name="stand" qpos="-0.888"/>
  </keyframe>
</mujoco>
)";
    }

    gobot::Ref<gobot::ResourceFormatLoaderMJCF> loader = gobot::MakeRef<gobot::ResourceFormatLoaderMJCF>();
    gobot::Ref<gobot::PackedScene> packed_scene =
            gobot::dynamic_pointer_cast<gobot::PackedScene>(loader->Load(fixture_path.string()));
    ASSERT_TRUE(packed_scene.IsValid());

    gobot::Node* root_node = packed_scene->Instantiate();
    ASSERT_NE(root_node, nullptr);

    auto* knee = gobot::Object::PointerCastTo<gobot::Joint3D>(FindNodeByName(root_node, "knee"));
    ASSERT_NE(knee, nullptr);
    EXPECT_NEAR(knee->GetJointPosition(), -0.888, 1.0e-6);
    EXPECT_NEAR(knee->GetInitialPosition(), -0.888, 1.0e-6);
    EXPECT_NEAR(knee->GetArmature(), 0.01, 1.0e-6);
    EXPECT_NEAR(knee->GetFrictionLoss(), 0.2, 1.0e-6);
    EXPECT_EQ(knee->GetDriveMode(), gobot::JointDriveMode::Position);
    EXPECT_NEAR(knee->GetDriveStiffness(), 40.0, 1.0e-9);
    EXPECT_NEAR(knee->GetControlLowerLimit(), -2.0, 1.0e-9);
    EXPECT_NEAR(knee->GetControlUpperLimit(), -0.5, 1.0e-9);
    EXPECT_NEAR(knee->GetForceLowerLimit(), -12.0, 1.0e-9);
    EXPECT_NEAR(knee->GetForceUpperLimit(), 12.0, 1.0e-9);

    auto* collision =
            gobot::Object::PointerCastTo<gobot::CollisionShape3D>(FindNodeByName(root_node, "leg_capsule"));
    ASSERT_NE(collision, nullptr);
    gobot::Ref<gobot::CapsuleShape3D> capsule =
            gobot::dynamic_pointer_cast<gobot::CapsuleShape3D>(collision->GetShape());
    ASSERT_TRUE(capsule.IsValid());
    EXPECT_NEAR(capsule->GetRadius(), 0.03, 1.0e-6);
    EXPECT_NEAR(capsule->GetHeight(), 0.4, 1.0e-6);
    ASSERT_TRUE(collision->GetPhysicsMaterial().IsValid());
    EXPECT_NEAR(collision->GetPhysicsMaterial()->GetSlidingFriction(), 0.8, 1.0e-6);
    EXPECT_NEAR(collision->GetPhysicsMaterial()->GetTorsionalFriction(), 0.02, 1.0e-6);
    EXPECT_NEAR(collision->GetPhysicsMaterial()->GetRollingFriction(), 0.003, 1.0e-6);
    EXPECT_NEAR(collision->GetPhysicsMaterial()->GetContactCompliance(), 0.0001, 1.0e-9);
    EXPECT_NEAR(collision->GetPhysicsMaterial()->GetContactDamping(), 0.9, 1.0e-6);
    EXPECT_EQ(collision->GetCollisionLayer(), 2u);
    EXPECT_EQ(collision->GetCollisionMask(), 4u);
    EXPECT_NEAR(collision->GetContactOffset(), 0.001, 1.0e-9);
    EXPECT_NEAR(collision->GetRestOffset(), 0.0008, 1.0e-9);

    gobot::Object::Delete(root_node);
}

TEST(TestResourceFormatMJCF, imports_site_imu_and_touch_sensors_as_gobot_sensor_nodes) {
    if (!gobot::ResourceFormatLoaderMJCF::IsMuJoCoAvailable()) {
        GTEST_SKIP() << "MuJoCo support is not enabled.";
    }

    const std::filesystem::path fixture_path =
            std::filesystem::temp_directory_path() / "gobot_mjcf_sensor_nodes.xml";
    {
        std::ofstream file(fixture_path);
        file << R"(<mujoco model="sensor_bot">
  <worldbody>
    <body name="base" pos="0 0 0.3">
      <freejoint name="floating_base_joint"/>
      <geom name="base_collision" type="box" size="0.05 0.05 0.05"/>
      <site name="imu_site" pos="0.1 0.2 0.3" size="0.02"/>
      <site name="foot_site" pos="0 0 -0.1" size="0.05"/>
    </body>
  </worldbody>
  <sensor>
    <accelerometer name="imu_accel" site="imu_site" noise="0.01"/>
    <gyro name="imu_gyro" site="imu_site" noise="0.02"/>
    <velocimeter name="imu_lin_vel" site="imu_site" noise="0.03"/>
    <framequat name="imu_orientation" objtype="site" objname="imu_site"/>
    <touch name="foot_touch" site="foot_site" cutoff="25"/>
  </sensor>
</mujoco>
)";
    }

    gobot::Ref<gobot::ResourceFormatLoaderMJCF> loader = gobot::MakeRef<gobot::ResourceFormatLoaderMJCF>();
    gobot::Ref<gobot::PackedScene> packed_scene =
            gobot::dynamic_pointer_cast<gobot::PackedScene>(loader->Load(fixture_path.string()));
    ASSERT_TRUE(packed_scene.IsValid());

    gobot::Node* root_node = packed_scene->Instantiate();
    ASSERT_NE(root_node, nullptr);

    auto* base = gobot::Object::PointerCastTo<gobot::Link3D>(FindNodeByName(root_node, "base"));
    ASSERT_NE(base, nullptr);

    auto* imu = FindFirstNodeOfType<gobot::IMUSensor3D>(root_node);
    ASSERT_NE(imu, nullptr);
    EXPECT_EQ(imu->GetParent(), base);
    EXPECT_EQ(imu->GetName(), "imu");
    EXPECT_TRUE(imu->GetPosition().isApprox(gobot::Vector3(0.1, 0.2, 0.3), 1.0e-9));
    EXPECT_NEAR(imu->GetNoiseStddev(), 0.03, 1.0e-6);

    auto* contact = FindFirstNodeOfType<gobot::ContactSensor3D>(root_node);
    ASSERT_NE(contact, nullptr);
    EXPECT_EQ(contact->GetParent(), base);
    EXPECT_EQ(contact->GetName(), "foot_touch");
    EXPECT_TRUE(contact->GetPosition().isApprox(gobot::Vector3(0.0, 0.0, -0.1), 1.0e-9));
    EXPECT_NEAR(contact->GetRadius(), 0.05, 1.0e-6);
    EXPECT_NEAR(contact->GetMaxThreshold(), 25.0, 1.0e-6);

    gobot::Object::Delete(root_node);
}

TEST(TestResourceFormatMJCF, imports_go1_imu_velocimeter_as_imu_sensor_node) {
    if (!gobot::ResourceFormatLoaderMJCF::IsMuJoCoAvailable()) {
        GTEST_SKIP() << "MuJoCo support is not enabled.";
    }

    const std::filesystem::path fixture_path =
            std::filesystem::current_path() / "examples/go1/assets/xml/go1.xml";

    gobot::Ref<gobot::ResourceFormatLoaderMJCF> loader = gobot::MakeRef<gobot::ResourceFormatLoaderMJCF>();
    gobot::Ref<gobot::PackedScene> packed_scene =
            gobot::dynamic_pointer_cast<gobot::PackedScene>(loader->Load(fixture_path.string()));
    ASSERT_TRUE(packed_scene.IsValid());

    gobot::Node* root_node = packed_scene->Instantiate();
    ASSERT_NE(root_node, nullptr);

    auto* trunk = gobot::Object::PointerCastTo<gobot::Link3D>(FindNodeByName(root_node, "trunk"));
    ASSERT_NE(trunk, nullptr);

    auto* imu = FindFirstNodeOfType<gobot::IMUSensor3D>(root_node);
    ASSERT_NE(imu, nullptr);
    EXPECT_EQ(imu->GetParent(), trunk);
    EXPECT_EQ(imu->GetName(), "imu");
    EXPECT_TRUE(imu->GetPosition().isApprox(
            gobot::Vector3(-0.01592, -0.06659, -0.00617), 1.0e-9));

    gobot::Object::Delete(root_node);
}

TEST(TestResourceFormatMJCF, preserves_collision_exclusions_through_scene_and_physics_compilation) {
    if (!gobot::ResourceFormatLoaderMJCF::IsMuJoCoAvailable()) {
        GTEST_SKIP() << "MuJoCo support is not enabled.";
    }
    auto loader = gobot::MakeRef<gobot::ResourceFormatLoaderMJCF>();
    auto scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(
            loader->Load((std::filesystem::current_path() / "tests/fixtures/mjcf/collision_exclusions.xml").string()));
    ASSERT_TRUE(scene.IsValid());
    auto* root = scene->Instantiate();
    auto* robot = gobot::Object::PointerCastTo<gobot::Robot3D>(root);
    ASSERT_NE(robot, nullptr);
    const std::vector<std::array<std::string, 2>> expected{{"first", "second"}};
    EXPECT_EQ(robot->GetCollisionExclusions(), expected);
    auto packed = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed->Pack(robot));
    auto* clone = gobot::Object::PointerCastTo<gobot::Robot3D>(packed->Instantiate());
    ASSERT_NE(clone, nullptr);
    EXPECT_EQ(clone->GetCollisionExclusions(), expected);
    gobot::PhysicsSceneArtifact artifact;
    std::string error;
    gobot::CompiledPhysicsScene compiled;
    ASSERT_TRUE(gobot::PhysicsSceneCompiler::Compile(clone, &compiled, &error)) << error;
    ASSERT_TRUE(gobot::PhysicsServer::CompileSceneArtifact(
            gobot::PhysicsBackendType::MuJoCoCpu, compiled.snapshot, {}, &artifact, &error)) << error;
    EXPECT_NE(artifact.content.find("<exclude"), std::string::npos);
    EXPECT_NE(artifact.content.find("body1=\"excluded_links_first\""), std::string::npos);
    clone->SetCollisionExclusions({{"first", "missing_link"}});
    ASSERT_TRUE(gobot::PhysicsSceneCompiler::Compile(clone, &compiled, &error)) << error;
    EXPECT_FALSE(gobot::PhysicsServer::CompileSceneArtifact(
            gobot::PhysicsBackendType::MuJoCoCpu, compiled.snapshot, {}, &artifact, &error));
    EXPECT_NE(error.find("Invalid collision exclusion"), std::string::npos);
    gobot::Object::Delete(clone);
    gobot::Object::Delete(root);
}

TEST(TestResourceFormatMJCF, preserves_constraint_response_through_packed_scene) {
    if (!gobot::ResourceFormatLoaderMJCF::IsMuJoCoAvailable()) GTEST_SKIP();
    const auto path = std::filesystem::temp_directory_path() / "gobot_constraint_response.xml";
    {
        std::ofstream file(path);
        file << R"(<mujoco model="constraints"><compiler angle="radian"/>
          <worldbody><body name="base">
            <joint name="hinge" range="-1 1" solreflimit="-2500 -100" solimplimit="0 0.99 0.01 0.5 2"/>
            <geom name="contact" type="sphere" size="0.1" solimp="0.9 0.99 0.003 0.5 2"/>
            <body name="tip" pos="0 0 0.2">
              <joint name="soft" range="-1 1" solreflimit="0.03 0.8"/>
              <geom type="sphere" size="0.1"/>
            </body>
          </body></worldbody></mujoco>)";
    }
    auto loader = gobot::MakeRef<gobot::ResourceFormatLoaderMJCF>();
    auto scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(loader->Load(path.string()));
    ASSERT_TRUE(scene.IsValid());
    auto* root = scene->Instantiate();
    ASSERT_NE(root, nullptr);
    auto packed = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed->Pack(root));
    auto* clone = packed->Instantiate();
    ASSERT_NE(clone, nullptr);
    auto* joint = gobot::Object::PointerCastTo<gobot::Joint3D>(FindNodeByName(clone, "hinge"));
    ASSERT_NE(joint, nullptr);
    EXPECT_DOUBLE_EQ(joint->GetLimitStiffness(), 2500);
    EXPECT_DOUBLE_EQ(joint->GetLimitDamping(), 100);
    const std::vector<gobot::RealType> limit{0, .99, .01, .5, 2};
    EXPECT_EQ(joint->GetLimitImpedance(), limit);
    // Invalid curves do not corrupt existing authoring data.
    joint->SetLimitImpedance({0, 1});
    EXPECT_EQ(joint->GetLimitImpedance(), limit);
    auto* soft = gobot::Object::PointerCastTo<gobot::Joint3D>(FindNodeByName(clone, "soft"));
    ASSERT_NE(soft, nullptr);
    EXPECT_NEAR(soft->GetLimitCompliance(), .0009, 1.e-9);
    EXPECT_NEAR(soft->GetLimitDampingRatio(), .8, 1.e-7);
    auto* shape = gobot::Object::PointerCastTo<gobot::CollisionShape3D>(FindNodeByName(clone, "contact"));
    ASSERT_NE(shape, nullptr);
    const std::vector<gobot::RealType> impedance{.9, .99, .003, .5, 2};
    EXPECT_EQ(shape->GetPhysicsMaterial()->GetContactImpedance(), impedance);
    std::string error;
    gobot::CompiledPhysicsScene compiled;
    ASSERT_TRUE(gobot::PhysicsSceneCompiler::Compile(clone, &compiled, &error)) << error;
    gobot::PhysicsSceneArtifact artifact;
    ASSERT_TRUE(gobot::PhysicsServer::CompileSceneArtifact(
        gobot::PhysicsBackendType::MuJoCoCpu, compiled.snapshot, {}, &artifact, &error)) << error;
    const double kAttrTol = sizeof(gobot::RealType) == 8 ? 1e-12 : 1e-5;
    const auto hinge_solref = ParseXmlElementNumericAttr(
            artifact.content, "name=\"constraints_hinge\"", "solreflimit");
    ASSERT_EQ(hinge_solref.size(), 2u) << artifact.content;
    EXPECT_NEAR(hinge_solref[0], -2500.0, kAttrTol);
    EXPECT_NEAR(hinge_solref[1], -100.0, kAttrTol);

    const auto soft_solref = ParseXmlElementNumericAttr(
            artifact.content, "name=\"constraints_soft\"", "solreflimit");
    ASSERT_EQ(soft_solref.size(), 2u) << artifact.content;
    EXPECT_NEAR(soft_solref[0], 0.03, kAttrTol);
    EXPECT_NEAR(soft_solref[1], 0.8, kAttrTol);
    const auto compiled_path = path.parent_path() / "gobot_constraint_response_compiled.xml";
    { std::ofstream file(compiled_path); file << artifact.content; }
    auto reimported = gobot::dynamic_pointer_cast<gobot::PackedScene>(loader->Load(compiled_path.string()));
    ASSERT_TRUE(reimported.IsValid());
    auto* rebuilt = reimported->Instantiate();
    auto* rebuilt_joint = gobot::Object::PointerCastTo<gobot::Joint3D>(FindNodeByName(rebuilt, "constraints_hinge"));
    auto* rebuilt_shape = gobot::Object::PointerCastTo<gobot::CollisionShape3D>(FindNodeByName(rebuilt, "constraints_contact"));
    ASSERT_NE(rebuilt_joint, nullptr);
    ASSERT_NE(rebuilt_shape, nullptr);
    for (int i = 0; i < 5; ++i) {
        EXPECT_NEAR(rebuilt_joint->GetLimitImpedance()[i], limit[i], 1.e-6);
        EXPECT_NEAR(rebuilt_shape->GetPhysicsMaterial()->GetContactImpedance()[i], impedance[i], 1.e-6);
    }
    gobot::Object::Delete(rebuilt);
    compiled.snapshot.robots.front().joints.front().limit_impedance = {0, 1};
    EXPECT_FALSE(gobot::PhysicsServer::CompileSceneArtifact(
        gobot::PhysicsBackendType::MuJoCoCpu, compiled.snapshot, {}, &artifact, &error));
    EXPECT_NE(error.find("Invalid constraint"), std::string::npos);
    std::filesystem::remove(compiled_path);
    gobot::Object::Delete(clone);
    gobot::Object::Delete(root);
    std::filesystem::remove(path);
}

TEST(TestResourceFormatMJCF, reuse_import_does_not_mutate_cached_array_mesh_material) {
    if (!gobot::ResourceFormatLoaderMJCF::IsMuJoCoAvailable()) {
        GTEST_SKIP() << "MuJoCo support is not enabled.";
    }

    const std::filesystem::path fixture_path =
            std::filesystem::temp_directory_path() / "gobot_mjcf_reuse_shared_material.xml";
    const std::filesystem::path mesh_path =
            std::filesystem::current_path() / "tests/fixtures/mesh/tetrahedron.obj";
    {
        std::ofstream file(fixture_path);
        file << R"(<mujoco model="shared_mesh_material_bot">
  <asset>
    <mesh name="tetrahedron" file=")" << mesh_path.string() << R"("/>
  </asset>
  <worldbody>
    <body name="base">
      <geom name="tetrahedron_visual" type="mesh" mesh="tetrahedron" rgba="0.1 0.8 0.2 1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
)";
    }

    auto shared_mesh = gobot::MakeRef<gobot::ArrayMesh>();
    auto shared_material = gobot::MakeRef<gobot::PBRMaterial3D>();
    shared_material->SetAlbedo(gobot::Color{0.9f, 0.2f, 0.1f, 1.0f});
    shared_mesh->SetMaterial(shared_material);
    shared_mesh->SetPath(mesh_path.string(), true);

    auto loader = gobot::MakeRef<gobot::ResourceFormatLoaderMJCF>();
    auto scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(
            loader->Load(fixture_path.string(), {}, gobot::ResourceFormatLoader::CacheMode::Reuse));
    ASSERT_TRUE(scene.IsValid());
    auto* root = scene->Instantiate();
    ASSERT_NE(root, nullptr);

    EXPECT_EQ(shared_mesh->GetMaterial().Get(), shared_material.Get());
    auto* visual = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(
            FindNodeByName(root, "tetrahedron_visual"));
    ASSERT_NE(visual, nullptr);
    auto instance_mat = gobot::dynamic_pointer_cast<gobot::PBRMaterial3D>(visual->GetMaterial());
    ASSERT_TRUE(instance_mat.IsValid());
    EXPECT_FLOAT_EQ(instance_mat->GetAlbedo().red(), 0.1f);
    EXPECT_FLOAT_EQ(instance_mat->GetAlbedo().green(), 0.8f);
    EXPECT_FLOAT_EQ(instance_mat->GetAlbedo().blue(), 0.2f);

    gobot::Object::Delete(root);
    std::filesystem::remove(fixture_path);
}

TEST(TestResourceFormatMJCF, round_trips_ball_joint_through_jscn_and_mujoco_compiler) {
    if (!gobot::ResourceFormatLoaderMJCF::IsMuJoCoAvailable()) {
        GTEST_SKIP() << "MuJoCo support is not enabled.";
    }

    const std::filesystem::path fixture_dir =
            std::filesystem::temp_directory_path() / "gobot_mjcf_ball_joint_roundtrip";
    std::filesystem::remove_all(fixture_dir);
    std::filesystem::create_directories(fixture_dir);

    const std::filesystem::path mjcf_path = fixture_dir / "ball_pendulum.xml";
    {
        std::ofstream file(mjcf_path);
        file << R"(<mujoco model="ball_pendulum">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="0 0 1">
      <geom name="base_geom" type="sphere" size="0.05"/>
      <body name="pendulum" pos="0 0 -0.2">
        <joint name="hip_ball" type="ball" pos="0 0 0.2" damping="0.1"/>
        <geom name="pendulum_geom" type="sphere" size="0.08"/>
      </body>
    </body>
  </worldbody>
</mujoco>
)";
    }

    gobot::ProjectSettings project_settings;
    ASSERT_TRUE(project_settings.SetProjectPath(fixture_dir.string()));
    auto scene_loader = gobot::MakeRef<gobot::ResourceFormatLoaderScene>();
    auto scene_saver = gobot::MakeRef<gobot::ResourceFormatSaverScene>();
    gobot::ResourceLoader::AddResourceFormatLoader(scene_loader, true);
    gobot::ResourceSaver::AddResourceFormatSaver(scene_saver, true);

    auto mjcf_loader = gobot::MakeRef<gobot::ResourceFormatLoaderMJCF>();
    auto imported = gobot::dynamic_pointer_cast<gobot::PackedScene>(
            mjcf_loader->Load(mjcf_path.string(), {}, gobot::ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(imported.IsValid());

    gobot::Node* imported_root = imported->Instantiate();
    ASSERT_NE(imported_root, nullptr);
    auto* imported_joint = gobot::Object::PointerCastTo<gobot::Joint3D>(
            FindNodeByName(imported_root, "hip_ball"));
    ASSERT_NE(imported_joint, nullptr);
    EXPECT_EQ(imported_joint->GetJointType(), gobot::JointType::Ball);

    auto packed = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed->Pack(imported_root));
    ASSERT_TRUE(gobot::ResourceSaver::Save(packed, "res://ball_pendulum.jscn"));

    auto reloaded = gobot::dynamic_pointer_cast<gobot::PackedScene>(
            gobot::ResourceLoader::Load(
                    "res://ball_pendulum.jscn",
                    "PackedScene",
                    gobot::ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(reloaded.IsValid());
    gobot::Node* reloaded_root = reloaded->Instantiate();
    ASSERT_NE(reloaded_root, nullptr);
    auto* reloaded_joint = gobot::Object::PointerCastTo<gobot::Joint3D>(
            FindNodeByName(reloaded_root, "hip_ball"));
    ASSERT_NE(reloaded_joint, nullptr);
    EXPECT_EQ(reloaded_joint->GetJointType(), gobot::JointType::Ball);

    std::string error;
    gobot::CompiledPhysicsScene compiled;
    ASSERT_TRUE(gobot::PhysicsSceneCompiler::Compile(reloaded_root, &compiled, &error)) << error;
    gobot::PhysicsSceneArtifact artifact;
    ASSERT_TRUE(gobot::PhysicsServer::CompileSceneArtifact(
            gobot::PhysicsBackendType::MuJoCoCpu, compiled.snapshot, {}, &artifact, &error))
            << error;
    EXPECT_NE(artifact.content.find("type=\"ball\""), std::string::npos) << artifact.content;
    EXPECT_EQ(artifact.nq, 4);
    EXPECT_EQ(artifact.nv, 3);

    gobot::ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    gobot::ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    gobot::Object::Delete(reloaded_root);
    gobot::Object::Delete(imported_root);
    std::filesystem::remove_all(fixture_dir);
}

TEST(TestResourceFormatMJCF, roundtrips_multi_joint_body_gravcomp_mimic_and_named_world_geom) {
    if (!gobot::ResourceFormatLoaderMJCF::IsMuJoCoAvailable()) {
        GTEST_SKIP() << "MuJoCo support is disabled in this build.";
    }

    const std::filesystem::path fixture_dir =
            std::filesystem::temp_directory_path() / "gobot_mjcf_s1_1_roundtrip_test";
    std::filesystem::remove_all(fixture_dir);
    std::filesystem::create_directories(fixture_dir);
    const std::filesystem::path mjcf_path = fixture_dir / "mobile_gripper.xml";
    {
        std::ofstream file(mjcf_path);
        file << R"(<mujoco model="mobile_gripper">
  <worldbody>
    <geom name="pickup_table_top" type="box" pos="0 0 -0.05" size="0.5 0.5 0.05"/>
    <body name="base_link" pos="0 0 0.2" gravcomp="1">
      <inertial pos="0 0 0" mass="10" diaginertia="0.5 0.5 0.5"/>
      <joint name="base_x_joint" type="slide" axis="1 0 0"/>
      <joint name="base_y_joint" type="slide" axis="0 1 0"/>
      <joint name="base_yaw_joint" type="hinge" axis="0 0 1"/>
      <body name="moving_jaw_link" pos="0.1 0 0" gravcomp="1">
        <inertial pos="0 0 0" mass="0.2" diaginertia="0.001 0.001 0.001"/>
        <joint name="moving_jaw_joint" type="slide" axis="0 1 0" range="0 0.05"/>
      </body>
      <body name="counter_jaw_link" pos="0.1 0 0" gravcomp="1">
        <inertial pos="0 0 0" mass="0.2" diaginertia="0.001 0.001 0.001"/>
        <joint name="counter_jaw_joint" type="slide" axis="0 -1 0" range="0 0.05"/>
      </body>
    </body>
  </worldbody>
  <equality>
    <joint name="jaw_linkage" joint1="counter_jaw_joint" joint2="moving_jaw_joint" polycoef="0.005 1 0 0 0" solref="0.006 1" solimp="0.95 0.99 0.001 0.5 2"/>
  </equality>
  <actuator>
    <position name="moving_jaw_act" joint="moving_jaw_joint" kp="200"/>
  </actuator>
</mujoco>)";
    }

    gobot::ProjectSettings project_settings;
    ASSERT_TRUE(project_settings.SetProjectPath(fixture_dir.string()));
    auto scene_loader = gobot::MakeRef<gobot::ResourceFormatLoaderScene>();
    auto scene_saver = gobot::MakeRef<gobot::ResourceFormatSaverScene>();
    gobot::ResourceLoader::AddResourceFormatLoader(scene_loader, true);
    gobot::ResourceSaver::AddResourceFormatSaver(scene_saver, true);

    auto mjcf_loader = gobot::MakeRef<gobot::ResourceFormatLoaderMJCF>();
    auto imported = gobot::dynamic_pointer_cast<gobot::PackedScene>(
            mjcf_loader->Load(mjcf_path.string(), {}, gobot::ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(imported.IsValid());

    gobot::Node* imported_root = imported->Instantiate();
    ASSERT_NE(imported_root, nullptr);

    auto packed = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed->Pack(imported_root));
    ASSERT_TRUE(gobot::ResourceSaver::Save(packed, "res://mobile_gripper.jscn"));

    auto reloaded = gobot::dynamic_pointer_cast<gobot::PackedScene>(
            gobot::ResourceLoader::Load(
                    "res://mobile_gripper.jscn",
                    "PackedScene",
                    gobot::ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(reloaded.IsValid());
    gobot::Node* reloaded_root = reloaded->Instantiate();
    ASSERT_NE(reloaded_root, nullptr);

    auto* base_link = gobot::Object::PointerCastTo<gobot::Link3D>(FindNodeByName(reloaded_root, "base_link"));
    ASSERT_NE(base_link, nullptr);
    EXPECT_DOUBLE_EQ(base_link->GetGravityCompensation(), 1.0);

    auto* counter_joint = gobot::Object::PointerCastTo<gobot::Joint3D>(
            FindNodeByName(reloaded_root, "counter_jaw_joint"));
    ASSERT_NE(counter_joint, nullptr);
    EXPECT_EQ(counter_joint->GetMimicJoint(), "moving_jaw_joint");
    EXPECT_NEAR(counter_joint->GetMimicMultiplier(), 1.0, 1e-6);
    EXPECT_NEAR(counter_joint->GetMimicOffset(), 0.005, 1e-6);
    EXPECT_NEAR(counter_joint->GetMimicStiffness(), 0.0, 1e-6);
    EXPECT_NEAR(counter_joint->GetMimicDamping(), 0.0, 1e-6);
    EXPECT_NEAR(counter_joint->GetMimicCompliance(), 0.006 * 0.006, 1e-9);
    EXPECT_NEAR(counter_joint->GetMimicDampingRatio(), 1.0, 1e-6);
    const std::vector<gobot::RealType> expected_mimic_imp{0.95f, 0.99f, 0.001f, 0.5f, 2.0f};
    ASSERT_EQ(counter_joint->GetMimicImpedance().size(), 5u);
    for (std::size_t i = 0; i < 5; ++i) {
        EXPECT_NEAR(counter_joint->GetMimicImpedance()[i], expected_mimic_imp[i], 1e-6);
    }

    std::string error;
    gobot::CompiledPhysicsScene compiled;
    ASSERT_TRUE(gobot::PhysicsSceneCompiler::Compile(reloaded_root, &compiled, &error)) << error;
    gobot::PhysicsSceneArtifact artifact;
    ASSERT_TRUE(gobot::PhysicsServer::CompileSceneArtifact(
            gobot::PhysicsBackendType::MuJoCoCpu, compiled.snapshot, {}, &artifact, &error))
            << error;

    EXPECT_EQ(artifact.nq, 5);
    EXPECT_EQ(artifact.nv, 5);
    EXPECT_EQ(artifact.njoint, 5);
    EXPECT_NE(artifact.content.find("name=\"pickup_table_top\""), std::string::npos) << artifact.content;
    EXPECT_NE(artifact.content.find("gravcomp=\"1\""), std::string::npos) << artifact.content;
    EXPECT_NE(artifact.content.find("name=\"mobile_gripper_base_x_joint\""), std::string::npos);
    EXPECT_NE(artifact.content.find("name=\"mobile_gripper_base_y_joint\""), std::string::npos);
    EXPECT_NE(artifact.content.find("name=\"mobile_gripper_base_yaw_joint\""), std::string::npos);
    EXPECT_NE(artifact.content.find("<equality>"), std::string::npos) << artifact.content;
    EXPECT_NE(artifact.content.find("joint1=\"mobile_gripper_counter_jaw_joint\""), std::string::npos);
    EXPECT_NE(artifact.content.find("joint2=\"mobile_gripper_moving_jaw_joint\""), std::string::npos);
    const double kAttrTol = sizeof(gobot::RealType) == 8 ? 1e-12 : 1e-5;
    const auto eq_solref = ParseXmlElementNumericAttr(
            artifact.content, "name=\"mobile_gripper_counter_jaw_joint_mimic\"", "solref");
    ASSERT_GE(eq_solref.size(), 1u) << artifact.content;
    ASSERT_LE(eq_solref.size(), 2u) << artifact.content;
    EXPECT_NEAR(eq_solref[0], 0.006, kAttrTol);
    if (eq_solref.size() == 2u) {
        EXPECT_NEAR(eq_solref[1], 1.0, kAttrTol);
    }

    const auto eq_solimp = ParseXmlElementNumericAttr(
            artifact.content, "name=\"mobile_gripper_counter_jaw_joint_mimic\"", "solimp");
    ASSERT_GE(eq_solimp.size(), 2u) << artifact.content;
    ASSERT_LE(eq_solimp.size(), 5u) << artifact.content;
    constexpr std::array<double, 5> kDefaultSolimp{0.9, 0.95, 0.001, 0.5, 2.0};
    constexpr std::array<double, 5> kExpectedSolimp{0.95, 0.99, 0.001, 0.5, 2.0};
    for (std::size_t i = 0; i < 5; ++i) {
        const double effective = i < eq_solimp.size() ? eq_solimp[i] : kDefaultSolimp[i];
        EXPECT_NEAR(effective, kExpectedSolimp[i], kAttrTol);
    }

    gobot::ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    gobot::ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    gobot::Object::Delete(reloaded_root);
    gobot::Object::Delete(imported_root);
    std::filesystem::remove_all(fixture_dir);
}

#ifdef GOBOT_HAS_MUJOCO
namespace {

struct MuJoCoModelDeleter {
    void operator()(mjModel* model) const {
        if (model != nullptr) {
            mj_deleteModel(model);
        }
    }
};

struct MuJoCoDataDeleter {
    void operator()(mjData* data) const {
        if (data != nullptr) {
            mj_deleteData(data);
        }
    }
};

using UniqueMjModel = std::unique_ptr<mjModel, MuJoCoModelDeleter>;
using UniqueMjData = std::unique_ptr<mjData, MuJoCoDataDeleter>;

UniqueMjModel CompileMuJoCoXmlString(const std::string& xml, std::string* error_out = nullptr) {
    char parse_error[1024] = {};
    std::unique_ptr<mjSpec, decltype(&mj_deleteSpec)> spec(
            mj_parseXMLString(xml.c_str(), nullptr, parse_error, sizeof(parse_error)),
            mj_deleteSpec);
    if (!spec) {
        if (error_out != nullptr) {
            *error_out = parse_error;
        }
        return {};
    }
    UniqueMjModel model(mj_compile(spec.get(), nullptr));
    if (!model && error_out != nullptr) {
        const char* compile_error = mjs_getError(spec.get());
        *error_out = compile_error != nullptr ? compile_error : "unknown MuJoCo compile error";
    }
    return model;
}

void ExpectQuatEquivalent(const mjtNum* q1, const mjtNum* q2, double tol) {
    const double dot = q1[0] * q2[0] + q1[1] * q2[1] + q1[2] * q2[2] + q1[3] * q2[3];
    const double sign = dot < 0.0 ? -1.0 : 1.0;
    for (int i = 0; i < 4; ++i) {
        EXPECT_NEAR(q1[i], sign * q2[i], tol);
    }
}

} // namespace

TEST(TestResourceFormatMJCF, preserves_mimic_solref_solimp_and_dynamic_tracking_through_jscn) {
    const std::filesystem::path fixture_dir =
            std::filesystem::temp_directory_path() / "gobot_mjcf_s1_1_solref_solimp_test";
    std::filesystem::remove_all(fixture_dir);
    std::filesystem::create_directories(fixture_dir);

    const auto make_gripper_xml = [](const std::string& solref_attr, const std::string& solimp_attr) {
        return std::string(R"(<mujoco model="hybrid_jaw">
  <option timestep="0.002" gravity="0 0 0"/>
  <compiler angle="radian"/>
  <worldbody>
    <body name="palm" pos="0 0 0.5">
      <inertial pos="0 0 0" mass="5" diaginertia="0.1 0.1 0.1"/>
      <body name="moving_jaw" pos="0.05 0 0">
        <inertial pos="0 0 0" mass="0.2" diaginertia="0.001 0.001 0.001"/>
        <joint name="moving_jaw_joint" type="slide" axis="0 1 0" range="-0.05 0.05" limited="true" damping="0.5"/>
        <geom name="moving_pad" type="box" size="0.02 0.01 0.02"/>
      </body>
      <body name="follower_jaw" pos="0.05 0.1 0">
        <inertial pos="0 0 0" mass="0.2" diaginertia="0.001 0.001 0.001"/>
        <joint name="follower_jaw_joint" type="slide" axis="0 -1 0" range="-0.05 0.05" limited="true" damping="0.5"/>
        <geom name="follower_pad" type="box" size="0.02 0.01 0.02"/>
      </body>
      <body name="spring_master" pos="-0.05 0 0">
        <inertial pos="0 0 0" mass="0.2" diaginertia="0.001 0.001 0.001"/>
        <joint name="spring_master_joint" type="hinge" axis="0 0 1" range="-1 1" limited="true" damping="0.2"/>
        <geom name="spring_master_geom" type="box" size="0.02 0.02 0.02"/>
      </body>
      <body name="spring_follower" pos="-0.05 0.1 0">
        <inertial pos="0 0 0" mass="0.2" diaginertia="0.001 0.001 0.001"/>
        <joint name="spring_follower_joint" type="hinge" axis="0 0 1" range="-1 1" limited="true" damping="0.2"/>
        <geom name="spring_follower_geom" type="box" size="0.02 0.02 0.02"/>
      </body>
    </body>
  </worldbody>
  <equality>
    <joint name="left_hybrid_linkage" joint1="follower_jaw_joint" joint2="moving_jaw_joint"
           polycoef="0 1 0 0 0" )") + solref_attr + " " + solimp_attr + R"(/>
    <joint name="direct_spring_linkage" joint1="spring_follower_joint" joint2="spring_master_joint"
           polycoef="0 1 0 0 0" solref="-2500 -100" solimp="0.88 0.97 0.002 0.4 3"/>
  </equality>
  <actuator>
    <position name="moving_jaw_act" joint="moving_jaw_joint" kp="400" kv="20"/>
    <position name="spring_master_act" joint="spring_master_joint" kp="50" kv="5"/>
  </actuator>
</mujoco>)";
    };

    const std::string tight_xml = make_gripper_xml(
            R"(solref="0.006 1")", R"(solimp="0.95 0.99 0.001 0.5 2")");
    const std::string default_xml = make_gripper_xml(
            R"(solref="0.02 1")", R"(solimp="0.9 0.95 0.001 0.5 2")");

    const std::filesystem::path mjcf_path = fixture_dir / "hybrid_jaw.xml";
    {
        std::ofstream file(mjcf_path);
        file << tight_xml;
    }

    gobot::ProjectSettings project_settings;
    ASSERT_TRUE(project_settings.SetProjectPath(fixture_dir.string()));
    auto scene_loader = gobot::MakeRef<gobot::ResourceFormatLoaderScene>();
    auto scene_saver = gobot::MakeRef<gobot::ResourceFormatSaverScene>();
    gobot::ResourceLoader::AddResourceFormatLoader(scene_loader, true);
    gobot::ResourceSaver::AddResourceFormatSaver(scene_saver, true);

    auto mjcf_loader = gobot::MakeRef<gobot::ResourceFormatLoaderMJCF>();
    auto imported = gobot::dynamic_pointer_cast<gobot::PackedScene>(
            mjcf_loader->Load(mjcf_path.string(), {}, gobot::ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(imported.IsValid()) << mjcf_loader->GetLastError();

    gobot::Node* imported_root = imported->Instantiate();
    ASSERT_NE(imported_root, nullptr);
    auto packed = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed->Pack(imported_root));
    ASSERT_TRUE(gobot::ResourceSaver::Save(packed, "res://hybrid_jaw.jscn"));

    auto reloaded = gobot::dynamic_pointer_cast<gobot::PackedScene>(
            gobot::ResourceLoader::Load(
                    "res://hybrid_jaw.jscn",
                    "PackedScene",
                    gobot::ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(reloaded.IsValid());
    gobot::Node* reloaded_root = reloaded->Instantiate();
    ASSERT_NE(reloaded_root, nullptr);

    auto* spring_follower = gobot::Object::PointerCastTo<gobot::Joint3D>(
            FindNodeByName(reloaded_root, "spring_follower_joint"));
    ASSERT_NE(spring_follower, nullptr);
    EXPECT_NEAR(spring_follower->GetMimicStiffness(), 2500.0, 1e-5);
    EXPECT_NEAR(spring_follower->GetMimicDamping(), 100.0, 1e-5);

    std::string error;
    gobot::CompiledPhysicsScene compiled;
    ASSERT_TRUE(gobot::PhysicsSceneCompiler::Compile(reloaded_root, &compiled, &error)) << error;
    gobot::PhysicsWorldSettings settings;
    settings.gravity = {0.0, 0.0, 0.0};
    settings.fixed_time_step = 0.002;
    gobot::PhysicsSceneArtifact artifact;
    ASSERT_TRUE(gobot::PhysicsServer::CompileSceneArtifact(
            gobot::PhysicsBackendType::MuJoCoCpu, compiled.snapshot, settings, &artifact, &error))
            << error;

    std::string mj_err;
    UniqueMjModel orig_model = CompileMuJoCoXmlString(tight_xml, &mj_err);
    ASSERT_NE(orig_model, nullptr) << mj_err;
    UniqueMjModel recomp_model = CompileMuJoCoXmlString(artifact.content, &mj_err);
    ASSERT_NE(recomp_model, nullptr) << mj_err;
    UniqueMjModel default_model = CompileMuJoCoXmlString(default_xml, &mj_err);
    ASSERT_NE(default_model, nullptr) << mj_err;

    ASSERT_EQ(orig_model->neq, 2);
    ASSERT_EQ(recomp_model->neq, 2);

    const auto find_eq_by_follower = [](const mjModel* m, const std::string& follower_name) -> int {
        const int jid = mj_name2id(m, mjOBJ_JOINT, follower_name.c_str());
        for (int i = 0; i < m->neq; ++i) {
            if (m->eq_type[i] == mjEQ_JOINT && m->eq_obj1id[i] == jid) {
                return i;
            }
        }
        return -1;
    };

    const int orig_jaw_eq = find_eq_by_follower(orig_model.get(), "follower_jaw_joint");
    const int recomp_jaw_eq = find_eq_by_follower(recomp_model.get(), "hybrid_jaw_follower_jaw_joint");
    ASSERT_GE(orig_jaw_eq, 0);
    ASSERT_GE(recomp_jaw_eq, 0);
    EXPECT_NEAR(recomp_model->eq_solref[2 * recomp_jaw_eq + 0], 0.006, 1e-6);
    EXPECT_NEAR(recomp_model->eq_solref[2 * recomp_jaw_eq + 1], 1.0, 1e-6);
    for (int i = 0; i < mjNIMP; ++i) {
        EXPECT_NEAR(recomp_model->eq_solimp[mjNIMP * recomp_jaw_eq + i],
                    orig_model->eq_solimp[mjNIMP * orig_jaw_eq + i], 1e-6);
    }

    const int orig_spring_eq = find_eq_by_follower(orig_model.get(), "spring_follower_joint");
    const int recomp_spring_eq = find_eq_by_follower(recomp_model.get(), "hybrid_jaw_spring_follower_joint");
    ASSERT_GE(orig_spring_eq, 0);
    ASSERT_GE(recomp_spring_eq, 0);
    EXPECT_NEAR(recomp_model->eq_solref[2 * recomp_spring_eq + 0], -2500.0, 1e-4);
    EXPECT_NEAR(recomp_model->eq_solref[2 * recomp_spring_eq + 1], -100.0, 1e-4);
    for (int i = 0; i < mjNIMP; ++i) {
        EXPECT_NEAR(recomp_model->eq_solimp[mjNIMP * recomp_spring_eq + i],
                    orig_model->eq_solimp[mjNIMP * orig_spring_eq + i], 1e-6);
    }

    // Dynamic tracking comparison under identical master command + disturbing load on follower jaw.
    const auto run_tracking = [](const mjModel* m, const std::string& prefix) {
        UniqueMjData d(mj_makeData(m));
        const int m_jid = mj_name2id(m, mjOBJ_JOINT, (prefix + "moving_jaw_joint").c_str());
        const int f_jid = mj_name2id(m, mjOBJ_JOINT, (prefix + "follower_jaw_joint").c_str());
        const int act_id = mj_name2id(m, mjOBJ_ACTUATOR, (prefix + "moving_jaw_act").c_str());
        const int fallback_act = mj_name2id(m, mjOBJ_ACTUATOR, (prefix + "moving_jaw_joint_position").c_str());
        const int ctrl_id = act_id >= 0 ? act_id : fallback_act;
        EXPECT_GE(m_jid, 0);
        EXPECT_GE(f_jid, 0);
        EXPECT_GE(ctrl_id, 0);
        const int m_qadr = m->jnt_qposadr[m_jid];
        const int f_qadr = m->jnt_qposadr[f_jid];
        const int f_dof = m->jnt_dofadr[f_jid];
        double max_abs_err = 0.0;
        for (int step = 0; step < 150; ++step) {
            d->ctrl[ctrl_id] = 0.03;
            d->qfrc_applied[f_dof] = -15.0; // Resistive grasping force on follower jaw.
            mj_step(m, d.get());
            max_abs_err = std::max(max_abs_err, std::abs(d->qpos[f_qadr] - d->qpos[m_qadr]));
        }
        return std::array<double, 3>{d->qpos[m_qadr], d->qpos[f_qadr], max_abs_err};
    };

    const auto orig_res = run_tracking(orig_model.get(), "");
    const auto recomp_res = run_tracking(recomp_model.get(), "hybrid_jaw_");
    const auto default_res = run_tracking(default_model.get(), "");

    // Recompiled model matches original tight solref="0.006 1" trajectory and peak residual.
    EXPECT_NEAR(recomp_res[0], orig_res[0], 1e-5);
    EXPECT_NEAR(recomp_res[1], orig_res[1], 1e-5);
    EXPECT_NEAR(recomp_res[2], orig_res[2], 1e-5);
    // Tight solref="0.006 1" yields a strictly tighter tracking error than default solref="0.02 1".
    EXPECT_GT(default_res[2], orig_res[2] * 3.0)
            << "orig_err=" << orig_res[2] << " default_err=" << default_res[2];

    gobot::ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    gobot::ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    gobot::Object::Delete(reloaded_root);
    gobot::Object::Delete(imported_root);
    std::filesystem::remove_all(fixture_dir);
}

TEST(TestResourceFormatMJCF, rejects_unsupported_mjcf_joint_equalities_with_diagnostics) {
    const std::filesystem::path fixture_dir =
            std::filesystem::temp_directory_path() / "gobot_mjcf_s1_1_reject_eq_test";
    std::filesystem::remove_all(fixture_dir);
    std::filesystem::create_directories(fixture_dir);

    auto mjcf_loader = gobot::MakeRef<gobot::ResourceFormatLoaderMJCF>();
    const auto load_with_equality = [&](const std::string& filename, const std::string& equality_xml) {
        const std::filesystem::path path = fixture_dir / filename;
        std::ofstream file(path);
        file << R"(<mujoco model="eq_reject_bot">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <inertial pos="0 0 0" mass="2" diaginertia="0.1 0.1 0.1"/>
      <body name="link1" pos="0.1 0 0">
        <inertial pos="0 0 0" mass="0.2" diaginertia="0.01 0.01 0.01"/>
        <joint name="j1" type="hinge" axis="0 0 1"/>
      </body>
      <body name="link2" pos="0.2 0 0">
        <inertial pos="0 0 0" mass="0.2" diaginertia="0.01 0.01 0.01"/>
        <joint name="j2" type="hinge" axis="0 0 1"/>
      </body>
      <body name="link3" pos="0.3 0 0">
        <inertial pos="0 0 0" mass="0.2" diaginertia="0.01 0.01 0.01"/>
        <joint name="j3" type="hinge" axis="0 0 1"/>
      </body>
    </body>
  </worldbody>
  <equality>
)" << equality_xml << R"(
  </equality>
</mujoco>)";
        file.close();
        return mjcf_loader->Load(path.string(), {}, gobot::ResourceFormatLoader::CacheMode::Ignore);
    };

    // 1. Nonlinear quadratic polycoef must be rejected (no silent truncation).
    {
        auto res = load_with_equality(
                "nonlinear_quad.xml",
                R"(    <joint name="bad_quad" joint1="j2" joint2="j1" polycoef="0 1 0.5 0 0"/>)");
        EXPECT_FALSE(res.IsValid());
        EXPECT_NE(mjcf_loader->GetLastError().find("nonlinear"), std::string::npos)
                << mjcf_loader->GetLastError();
        EXPECT_NE(mjcf_loader->GetLastError().find("bad_quad"), std::string::npos)
                << mjcf_loader->GetLastError();
    }

    // 2. Nonlinear cubic and quartic terms must also be rejected.
    {
        auto res = load_with_equality(
                "nonlinear_cubic.xml",
                R"(    <joint name="bad_cubic" joint1="j2" joint2="j1" polycoef="0 1 0 0.25 0"/>)");
        EXPECT_FALSE(res.IsValid());
        EXPECT_NE(mjcf_loader->GetLastError().find("nonlinear"), std::string::npos)
                << mjcf_loader->GetLastError();
    }
    {
        auto res = load_with_equality(
                "nonlinear_quartic.xml",
                R"(    <joint name="bad_quartic" joint1="j2" joint2="j1" polycoef="0 1 0 0 -0.1"/>)");
        EXPECT_FALSE(res.IsValid());
        EXPECT_NE(mjcf_loader->GetLastError().find("nonlinear"), std::string::npos)
                << mjcf_loader->GetLastError();
    }

    // 3. Multiple active joint equalities targeting the same follower joint must be rejected.
    {
        auto res = load_with_equality(
                "duplicate_follower.xml",
                R"(    <joint name="eq_a" joint1="j2" joint2="j1" polycoef="0 1 0 0 0"/>
    <joint name="eq_b" joint1="j2" joint2="j3" polycoef="0 1 0 0 0"/>)");
        EXPECT_FALSE(res.IsValid());
        EXPECT_NE(mjcf_loader->GetLastError().find("multiple active joint equalities"), std::string::npos)
                << mjcf_loader->GetLastError();
        EXPECT_NE(mjcf_loader->GetLastError().find("j2"), std::string::npos)
                << mjcf_loader->GetLastError();
    }

    // 4. Active single-joint constant lock (without joint2) must be rejected.
    {
        auto res = load_with_equality(
                "single_joint_lock.xml",
                R"(    <joint name="lock_j1" joint1="j1" polycoef="0.2 0 0 0 0"/>)");
        EXPECT_FALSE(res.IsValid());
        EXPECT_NE(mjcf_loader->GetLastError().find("single-joint lock"), std::string::npos)
                << mjcf_loader->GetLastError();
    }

    // 5. Mixed-sign or zero solref and invalid solimp (dmin > dmax) must be rejected.
    {
        auto res = load_with_equality(
                "mixed_solref.xml",
                R"(    <joint name="bad_solref" joint1="j2" joint2="j1" polycoef="0 1 0 0 0" solref="-100 1"/>)");
        EXPECT_FALSE(res.IsValid());
        EXPECT_NE(mjcf_loader->GetLastError().find("solref"), std::string::npos)
                << mjcf_loader->GetLastError();
    }
    {
        auto res = load_with_equality(
                "invalid_solimp.xml",
                R"(    <joint name="bad_solimp" joint1="j2" joint2="j1" polycoef="0 1 0 0 0" solimp="0.98 0.90 0.001 0.5 2"/>)");
        EXPECT_FALSE(res.IsValid());
        EXPECT_NE(mjcf_loader->GetLastError().find("solimp"), std::string::npos)
                << mjcf_loader->GetLastError();
    }

    // 6. Cyclic active joint equalities (j1 -> j2 -> j1) must be rejected.
    {
        auto res = load_with_equality(
                "cyclic_eq.xml",
                R"(    <joint name="c1" joint1="j1" joint2="j2" polycoef="0 1 0 0 0"/>
    <joint name="c2" joint1="j2" joint2="j1" polycoef="0 1 0 0 0"/>)");
        EXPECT_FALSE(res.IsValid());
        EXPECT_NE(mjcf_loader->GetLastError().find("cyclic"), std::string::npos)
                << mjcf_loader->GetLastError();
    }

    // 7. Inactive nonlinear equality (active="false") is ignored rather than falsely rejected.
    {
        auto res = load_with_equality(
                "inactive_nonlinear.xml",
                R"(    <joint name="disabled_nl" active="false" joint1="j2" joint2="j1" polycoef="0 1 0.5 0 0"/>)");
        EXPECT_TRUE(res.IsValid()) << mjcf_loader->GetLastError();
    }

    std::filesystem::remove_all(fixture_dir);
}

TEST(TestResourceFormatMJCF, roundtrips_nonzero_joint_ref_negative_multiplier_and_offset_equivalently) {
    const std::filesystem::path fixture_dir =
            std::filesystem::temp_directory_path() / "gobot_mjcf_s1_1_nonzero_ref_test";
    std::filesystem::remove_all(fixture_dir);
    std::filesystem::create_directories(fixture_dir);

    const std::string orig_xml = R"(<mujoco model="ref_mimic_bot">
  <option timestep="0.002" gravity="0 0 0"/>
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <inertial pos="0 0 0" mass="10" diaginertia="1 1 1"/>
      <body name="master_hinge_link" pos="0.2 0 0">
        <inertial pos="0.15 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>
        <joint name="master_hinge" type="hinge" pos="0.05 -0.02 0" axis="0 0 1"
               ref="0.3" range="-0.5 1.2" limited="true" damping="0.3"/>
        <geom name="master_hinge_box" type="box" pos="0.15 0.02 0" size="0.12 0.02 0.02"/>
      </body>
      <body name="follower_hinge_link" pos="0.2 0.35 0">
        <inertial pos="0.15 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>
        <joint name="follower_hinge" type="hinge" pos="-0.03 0.04 0" axis="0 0 1"
               ref="-0.4" range="-1.5 0.6" limited="true" damping="0.3"/>
        <geom name="follower_hinge_box" type="box" pos="0.15 -0.01 0" size="0.12 0.02 0.02"/>
      </body>
      <body name="master_slide_link" pos="-0.2 0 0">
        <inertial pos="0 0 0" mass="0.4" diaginertia="0.005 0.005 0.005"/>
        <joint name="master_slide" type="slide" axis="1 0 0"
               ref="0.02" range="-0.03 0.08" limited="true" damping="0.5"/>
        <geom name="master_slide_box" type="box" pos="0 0 0.04" size="0.03 0.03 0.03"/>
      </body>
      <body name="follower_slide_link" pos="-0.2 0.25 0">
        <inertial pos="0 0 0" mass="0.4" diaginertia="0.005 0.005 0.005"/>
        <joint name="follower_slide" type="slide" axis="1 0 0"
               ref="-0.015" range="-0.10 0.06" limited="true" damping="0.5"/>
        <geom name="follower_slide_box" type="box" pos="0 0 0.04" size="0.03 0.03 0.03"/>
      </body>
      <body name="offset_range_link" pos="0 -0.3 0">
        <inertial pos="0.1 0 0" mass="0.3" diaginertia="0.005 0.005 0.005"/>
        <joint name="offset_range_hinge" type="hinge" axis="0 1 0"
               ref="0.25" range="0.5 1.2" limited="true" damping="0.2"/>
        <geom name="offset_range_box" type="box" pos="0.1 0 0" size="0.08 0.02 0.02"/>
      </body>
    </body>
  </worldbody>
  <equality>
    <joint name="hinge_linkage" joint1="follower_hinge" joint2="master_hinge"
           polycoef="0.15 -0.8 0 0 0" solref="0.006 1" solimp="0.95 0.99 0.001 0.5 2"/>
    <joint name="slide_linkage" joint1="follower_slide" joint2="master_slide"
           polycoef="-0.01 -1.25 0 0 0" solref="-2500 -100" solimp="0.9 0.98 0.001 0.5 2"/>
  </equality>
  <actuator>
    <position name="master_hinge_act" joint="master_hinge" kp="200" kv="10"/>
    <position name="master_slide_act" joint="master_slide" kp="400" kv="15"/>
  </actuator>
</mujoco>)";

    const std::filesystem::path mjcf_path = fixture_dir / "ref_mimic_bot.xml";
    {
        std::ofstream file(mjcf_path);
        file << orig_xml;
    }

    gobot::ProjectSettings project_settings;
    ASSERT_TRUE(project_settings.SetProjectPath(fixture_dir.string()));
    auto scene_loader = gobot::MakeRef<gobot::ResourceFormatLoaderScene>();
    auto scene_saver = gobot::MakeRef<gobot::ResourceFormatSaverScene>();
    gobot::ResourceLoader::AddResourceFormatLoader(scene_loader, true);
    gobot::ResourceSaver::AddResourceFormatSaver(scene_saver, true);

    auto mjcf_loader = gobot::MakeRef<gobot::ResourceFormatLoaderMJCF>();
    auto imported = gobot::dynamic_pointer_cast<gobot::PackedScene>(
            mjcf_loader->Load(mjcf_path.string(), {}, gobot::ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(imported.IsValid()) << mjcf_loader->GetLastError();

    gobot::Node* imported_root = imported->Instantiate();
    ASSERT_NE(imported_root, nullptr);
    auto packed = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(packed->Pack(imported_root));
    ASSERT_TRUE(gobot::ResourceSaver::Save(packed, "res://ref_mimic_bot.jscn"));

    auto reloaded = gobot::dynamic_pointer_cast<gobot::PackedScene>(
            gobot::ResourceLoader::Load(
                    "res://ref_mimic_bot.jscn",
                    "PackedScene",
                    gobot::ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(reloaded.IsValid());
    gobot::Node* reloaded_root = reloaded->Instantiate();
    ASSERT_NE(reloaded_root, nullptr);

    // Verify joint_reference_position survived .jscn round-trip (including out-of-range ref).
    auto* offset_range_joint = gobot::Object::PointerCastTo<gobot::Joint3D>(
            FindNodeByName(reloaded_root, "offset_range_hinge"));
    ASSERT_NE(offset_range_joint, nullptr);
    EXPECT_NEAR(offset_range_joint->GetJointReferencePosition(), 0.25, 1e-6);
    EXPECT_NEAR(offset_range_joint->GetLowerLimit(), 0.5, 1e-6);
    EXPECT_NEAR(offset_range_joint->GetUpperLimit(), 1.2, 1e-6);

    std::string error;
    gobot::CompiledPhysicsScene compiled;
    ASSERT_TRUE(gobot::PhysicsSceneCompiler::Compile(reloaded_root, &compiled, &error)) << error;
    gobot::PhysicsWorldSettings settings;
    settings.gravity = {0.0, 0.0, 0.0};
    settings.fixed_time_step = 0.002;
    gobot::PhysicsSceneArtifact artifact;
    ASSERT_TRUE(gobot::PhysicsServer::CompileSceneArtifact(
            gobot::PhysicsBackendType::MuJoCoCpu, compiled.snapshot, settings, &artifact, &error))
            << error;

    std::string mj_err;
    UniqueMjModel orig_model = CompileMuJoCoXmlString(orig_xml, &mj_err);
    ASSERT_NE(orig_model, nullptr) << mj_err;
    UniqueMjModel recomp_model = CompileMuJoCoXmlString(artifact.content, &mj_err);
    ASSERT_NE(recomp_model, nullptr) << mj_err;

    const std::string prefix = "ref_mimic_bot_";
    const std::vector<std::string> joint_names{
            "master_hinge", "follower_hinge", "master_slide", "follower_slide", "offset_range_hinge"};
    const std::vector<std::string> body_names{
            "base", "master_hinge_link", "follower_hinge_link",
            "master_slide_link", "follower_slide_link", "offset_range_link"};
    const std::vector<std::string> geom_names{
            "master_hinge_box", "follower_hinge_box",
            "master_slide_box", "follower_slide_box", "offset_range_box"};

    // 1. Compare qpos0 (ref) and joint limits on every joint.
    for (const std::string& jname : joint_names) {
        const int orig_jid = mj_name2id(orig_model.get(), mjOBJ_JOINT, jname.c_str());
        const int recomp_jid = mj_name2id(recomp_model.get(), mjOBJ_JOINT, (prefix + jname).c_str());
        ASSERT_GE(orig_jid, 0) << jname;
        ASSERT_GE(recomp_jid, 0) << jname;
        EXPECT_EQ(recomp_model->jnt_limited[recomp_jid], orig_model->jnt_limited[orig_jid]) << jname;
        EXPECT_NEAR(recomp_model->jnt_range[2 * recomp_jid + 0],
                    orig_model->jnt_range[2 * orig_jid + 0], 1e-6) << jname;
        EXPECT_NEAR(recomp_model->jnt_range[2 * recomp_jid + 1],
                    orig_model->jnt_range[2 * orig_jid + 1], 1e-6) << jname;
        EXPECT_NEAR(recomp_model->qpos0[recomp_model->jnt_qposadr[recomp_jid]],
                    orig_model->qpos0[orig_model->jnt_qposadr[orig_jid]], 1e-6) << jname;
    }

    // 2. Compare initial world poses at qpos0 AND at arbitrary non-zero test configurations
    //    (including joint limits and equality residuals).
    UniqueMjData orig_data(mj_makeData(orig_model.get()));
    UniqueMjData recomp_data(mj_makeData(recomp_model.get()));

    const auto compare_kinematics_and_residuals = [&](const std::string& label) {
        mj_forward(orig_model.get(), orig_data.get());
        mj_forward(recomp_model.get(), recomp_data.get());
        for (const std::string& bname : body_names) {
            const int orig_bid = mj_name2id(orig_model.get(), mjOBJ_BODY, bname.c_str());
            const int recomp_bid = mj_name2id(recomp_model.get(), mjOBJ_BODY, (prefix + bname).c_str());
            ASSERT_GE(orig_bid, 0) << label << " " << bname;
            ASSERT_GE(recomp_bid, 0) << label << " " << bname;
            for (int c = 0; c < 3; ++c) {
                EXPECT_NEAR(recomp_data->xpos[3 * recomp_bid + c],
                            orig_data->xpos[3 * orig_bid + c], 2e-5) << label << " " << bname;
            }
            ExpectQuatEquivalent(recomp_data->xquat + 4 * recomp_bid,
                                 orig_data->xquat + 4 * orig_bid, 2e-5);
        }
        for (const std::string& gname : geom_names) {
            const int orig_gid = mj_name2id(orig_model.get(), mjOBJ_GEOM, gname.c_str());
            const int recomp_gid = mj_name2id(recomp_model.get(), mjOBJ_GEOM, (prefix + gname).c_str());
            ASSERT_GE(orig_gid, 0) << label << " " << gname;
            ASSERT_GE(recomp_gid, 0) << label << " " << gname;
            for (int c = 0; c < 3; ++c) {
                EXPECT_NEAR(recomp_data->geom_xpos[3 * recomp_gid + c],
                            orig_data->geom_xpos[3 * orig_gid + c], 2e-5) << label << " " << gname;
            }
            for (int c = 0; c < 9; ++c) {
                EXPECT_NEAR(recomp_data->geom_xmat[9 * recomp_gid + c],
                            orig_data->geom_xmat[9 * orig_gid + c], 2e-5) << label << " " << gname;
            }
        }
        // Equality constraint position residuals (efc_pos for mjCNSTR_EQUALITY rows) must match.
        auto get_eq_residual = [](const mjModel* m, const mjData* d, const std::string& follower_jname) {
            const int jid = mj_name2id(m, mjOBJ_JOINT, follower_jname.c_str());
            for (int row = 0; row < d->nefc; ++row) {
                if (d->efc_type[row] == mjCNSTR_EQUALITY) {
                    const int eq_id = d->efc_id[row];
                    if (m->eq_type[eq_id] == mjEQ_JOINT && m->eq_obj1id[eq_id] == jid) {
                        return d->efc_pos[row];
                    }
                }
            }
            return std::numeric_limits<double>::quiet_NaN();
        };
        EXPECT_NEAR(get_eq_residual(recomp_model.get(), recomp_data.get(), prefix + "follower_hinge"),
                    get_eq_residual(orig_model.get(), orig_data.get(), "follower_hinge"), 2e-5) << label;
        EXPECT_NEAR(get_eq_residual(recomp_model.get(), recomp_data.get(), prefix + "follower_slide"),
                    get_eq_residual(orig_model.get(), orig_data.get(), "follower_slide"), 2e-5) << label;
    };

    // Initial qpos0 pose comparison.
    compare_kinematics_and_residuals("initial_qpos0");

    // Arbitrary kinematic poses (including limits and out-of-range joint inside its limits).
    const std::vector<std::array<double, 5>> test_qpos{
            {0.8, -0.65, 0.05, -0.0625, 0.9},
            {-0.5, 0.39, -0.03, 0.0375, 0.5},
            {1.2, -0.97, 0.08, -0.10, 1.2}};
    for (std::size_t idx = 0; idx < test_qpos.size(); ++idx) {
        for (std::size_t j = 0; j < joint_names.size(); ++j) {
            const int ojid = mj_name2id(orig_model.get(), mjOBJ_JOINT, joint_names[j].c_str());
            const int rjid = mj_name2id(recomp_model.get(), mjOBJ_JOINT, (prefix + joint_names[j]).c_str());
            orig_data->qpos[orig_model->jnt_qposadr[ojid]] = test_qpos[idx][j];
            recomp_data->qpos[recomp_model->jnt_qposadr[rjid]] = test_qpos[idx][j];
        }
        compare_kinematics_and_residuals("config_" + std::to_string(idx));
    }

    // 3. Dynamic simulation across two setpoints comparing trajectories, linkage residuals, and geom poses.
    mj_resetData(orig_model.get(), orig_data.get());
    mj_resetData(recomp_model.get(), recomp_data.get());
    // Initialize offset_range_hinge identically inside its limits.
    {
        const int ojid = mj_name2id(orig_model.get(), mjOBJ_JOINT, "offset_range_hinge");
        const int rjid = mj_name2id(recomp_model.get(), mjOBJ_JOINT, (prefix + "offset_range_hinge").c_str());
        orig_data->qpos[orig_model->jnt_qposadr[ojid]] = 0.7;
        recomp_data->qpos[recomp_model->jnt_qposadr[rjid]] = 0.7;
    }
    const int orig_h_act = mj_name2id(orig_model.get(), mjOBJ_ACTUATOR, "master_hinge_act");
    const int orig_s_act = mj_name2id(orig_model.get(), mjOBJ_ACTUATOR, "master_slide_act");
    const int recomp_h_act = mj_name2id(recomp_model.get(), mjOBJ_ACTUATOR, (prefix + "master_hinge_position").c_str());
    const int recomp_s_act = mj_name2id(recomp_model.get(), mjOBJ_ACTUATOR, (prefix + "master_slide_position").c_str());
    ASSERT_GE(orig_h_act, 0);
    ASSERT_GE(orig_s_act, 0);
    ASSERT_GE(recomp_h_act, 0);
    ASSERT_GE(recomp_s_act, 0);

    const std::array<std::pair<double, double>, 2> targets{{{0.85, 0.06}, {-0.25, -0.02}}};
    for (std::size_t phase = 0; phase < targets.size(); ++phase) {
        orig_data->ctrl[orig_h_act] = targets[phase].first;
        recomp_data->ctrl[recomp_h_act] = targets[phase].first;
        orig_data->ctrl[orig_s_act] = targets[phase].second;
        recomp_data->ctrl[recomp_s_act] = targets[phase].second;
        for (int step = 0; step < 250; ++step) {
            mj_step(orig_model.get(), orig_data.get());
            mj_step(recomp_model.get(), recomp_data.get());
        }
        for (const std::string& jname : joint_names) {
            const int ojid = mj_name2id(orig_model.get(), mjOBJ_JOINT, jname.c_str());
            const int rjid = mj_name2id(recomp_model.get(), mjOBJ_JOINT, (prefix + jname).c_str());
            EXPECT_NEAR(recomp_data->qpos[recomp_model->jnt_qposadr[rjid]],
                        orig_data->qpos[orig_model->jnt_qposadr[ojid]], 2e-5)
                    << "phase=" << phase << " joint=" << jname;
        }
        // Verify expected negative-multiplier + non-zero-offset equilibrium relation:
        // (q_f - (-0.4)) == 0.15 + (-0.8) * (q_m - 0.3)
        const int r_mh = mj_name2id(recomp_model.get(), mjOBJ_JOINT, (prefix + "master_hinge").c_str());
        const int r_fh = mj_name2id(recomp_model.get(), mjOBJ_JOINT, (prefix + "follower_hinge").c_str());
        const double q_mh = recomp_data->qpos[recomp_model->jnt_qposadr[r_mh]];
        const double q_fh = recomp_data->qpos[recomp_model->jnt_qposadr[r_fh]];
        EXPECT_NEAR((q_fh - (-0.4)) - (0.15 + (-0.8) * (q_mh - 0.3)), 0.0, 2e-3);
        compare_kinematics_and_residuals("dynamic_phase_" + std::to_string(phase));
    }

    // 4. Verify Gobot MuJoCoPhysicsWorld runtime initial poses also match M_orig without double displacement.
    gobot::PhysicsServer physics_server;
    gobot::Ref<gobot::PhysicsWorld> world =
            physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu, settings);
    ASSERT_TRUE(world->Build(compiled.snapshot)) << world->GetLastError();

    mj_resetData(orig_model.get(), orig_data.get());
    // Joint3D clamps initial joint_position of offset_range_hinge to lower_limit (0.5).
    {
        const int ojid = mj_name2id(orig_model.get(), mjOBJ_JOINT, "offset_range_hinge");
        orig_data->qpos[orig_model->jnt_qposadr[ojid]] = 0.5;
    }
    mj_forward(orig_model.get(), orig_data.get());
    const gobot::PhysicsSceneState& runtime_state = world->GetSceneState();
    ASSERT_EQ(runtime_state.robots.size(), 1u);
    for (const gobot::PhysicsLinkState& link : runtime_state.robots.front().links) {
        const int orig_bid = mj_name2id(orig_model.get(), mjOBJ_BODY, link.link_name.c_str());
        ASSERT_GE(orig_bid, 0) << link.link_name;
        const gobot::Vector3 expected_pos(
                static_cast<gobot::RealType>(orig_data->xpos[3 * orig_bid + 0]),
                static_cast<gobot::RealType>(orig_data->xpos[3 * orig_bid + 1]),
                static_cast<gobot::RealType>(orig_data->xpos[3 * orig_bid + 2]));
        EXPECT_TRUE(link.global_transform.translation().isApprox(expected_pos, 2e-5))
                << link.link_name << " got=" << link.global_transform.translation().transpose()
                << " expected=" << expected_pos.transpose();
    }

    gobot::ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    gobot::ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    gobot::Object::Delete(reloaded_root);
    gobot::Object::Delete(imported_root);
    std::filesystem::remove_all(fixture_dir);
}

TEST(TestResourceFormatMJCF, imports_primitive_visuals_filters_collision_group_meshes_and_preserves_sites) {
    const std::filesystem::path fixture_dir =
            std::filesystem::temp_directory_path() / "gobot_mjcf_s12_visuals_and_sites";
    std::filesystem::remove_all(fixture_dir);
    std::filesystem::create_directories(fixture_dir);
    const std::filesystem::path mesh_path = fixture_dir / "hull.obj";
    {
        std::ofstream mesh_out(mesh_path);
        mesh_out << "v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nv 0 0 0.1\n"
                 << "f 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n";
    }
    const std::filesystem::path xml_path = fixture_dir / "visuals_and_sites.xml";
    {
        std::ofstream xml_out(xml_path);
        xml_out << R"(
<mujoco model="visuals_and_sites">
  <compiler angle="radian"/>
  <asset>
    <mesh name="hull_mesh" file="hull.obj"/>
  </asset>
  <worldbody>
    <geom name="world_table" type="box" pos="1 0 0.5" size="0.4 0.5 0.04" group="2" rgba="0.2 0.3 0.4 1"/>
    <body name="base_link" pos="0 0 0.5">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="dual_box" type="box" size="0.05 0.04 0.03" group="2" rgba="0.5 0.6 0.7 1"/>
      <geom name="dual_cyl" type="cylinder" size="0.02 0.06" pos="0.1 0 0" quat="0.70710678 0.70710678 0 0" group="2" rgba="0.1 0.2 0.3 1"/>
      <geom name="dual_sphere" type="sphere" size="0.03" pos="0 0.1 0" group="2" rgba="0.8 0.2 0.2 1"/>
      <geom name="dual_capsule" type="capsule" size="0.015 0.04" pos="0 -0.1 0" group="2" rgba="0.2 0.8 0.2 1"/>
      <geom name="visual_lip" type="cylinder" size="0.015 0.002" pos="0 0 -0.05" contype="0" conaffinity="0" group="2" rgba="0.1 0.1 0.1 1"/>
      <geom name="collision_only_hull" type="mesh" mesh="hull_mesh" group="3" contype="1" conaffinity="1" rgba="1 0.45 0.05 0.25"/>
      <geom name="debug_preview" type="capsule" size="0.05 0.05" group="4" contype="0" conaffinity="0"/>
      <site name="tool_tip" pos="0.01 -0.02 0.03" quat="0 1 0 0" size="0.002" group="4"/>
    </body>
  </worldbody>
</mujoco>
)";
    }

    gobot::ResourceFormatLoaderMJCF loader;
    gobot::Ref<gobot::Resource> resource =
            loader.Load(xml_path.string(), xml_path.string(), gobot::ResourceFormatLoader::CacheMode::Ignore);
    ASSERT_TRUE(resource.IsValid()) << loader.GetLastError();
    auto packed = gobot::dynamic_pointer_cast<gobot::PackedScene>(resource);
    ASSERT_TRUE(packed.IsValid());

    gobot::Node* root = packed->Instantiate();
    ASSERT_NE(root, nullptr);

    // Dual visual+collision primitives in group=2 emit both CollisionShape3D and MeshInstance3D (__visual).
    EXPECT_NE(gobot::Object::PointerCastTo<gobot::CollisionShape3D>(FindNodeByName(root, "world_table")), nullptr);
    EXPECT_NE(gobot::Object::PointerCastTo<gobot::MeshInstance3D>(FindNodeByName(root, "world_table__visual")), nullptr);
    EXPECT_NE(gobot::Object::PointerCastTo<gobot::CollisionShape3D>(FindNodeByName(root, "dual_box")), nullptr);
    auto* box_vis = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(FindNodeByName(root, "dual_box__visual"));
    ASSERT_NE(box_vis, nullptr);
    auto box_mesh = gobot::dynamic_pointer_cast<gobot::BoxMesh>(box_vis->GetMesh());
    ASSERT_TRUE(box_mesh.IsValid());
    EXPECT_TRUE(box_mesh->GetSize().isApprox(gobot::Vector3(0.10, 0.08, 0.06), 1e-5));

    // Tilted cylinder visual: geom_quat = Rx(+90 deg) maps MuJoCo +Z to -Y; visual CylinderMesh (local +Y)
    // rotated by geom_quat * Rx(+90 deg) must also map local +Y to -Y.
    EXPECT_NE(gobot::Object::PointerCastTo<gobot::CollisionShape3D>(FindNodeByName(root, "dual_cyl")), nullptr);
    auto* cyl_vis = gobot::Object::PointerCastTo<gobot::MeshInstance3D>(FindNodeByName(root, "dual_cyl__visual"));
    ASSERT_NE(cyl_vis, nullptr);
    auto cyl_mesh = gobot::dynamic_pointer_cast<gobot::CylinderMesh>(cyl_vis->GetMesh());
    ASSERT_TRUE(cyl_mesh.IsValid());
    EXPECT_NEAR(cyl_mesh->GetRadius(), 0.02, 1e-5);
    EXPECT_NEAR(cyl_mesh->GetHeight(), 0.12, 1e-5);
    const gobot::Vector3 cyl_axis_in_body = cyl_vis->GetTransform().linear() * gobot::Vector3::UnitY();
    EXPECT_TRUE(cyl_axis_in_body.isApprox(gobot::Vector3(0.0, -1.0, 0.0), 1e-4))
            << cyl_axis_in_body.transpose();

    EXPECT_NE(gobot::Object::PointerCastTo<gobot::CollisionShape3D>(FindNodeByName(root, "dual_sphere")), nullptr);
    EXPECT_NE(gobot::Object::PointerCastTo<gobot::MeshInstance3D>(FindNodeByName(root, "dual_sphere__visual")), nullptr);
    EXPECT_NE(gobot::Object::PointerCastTo<gobot::CollisionShape3D>(FindNodeByName(root, "dual_capsule")), nullptr);
    EXPECT_NE(gobot::Object::PointerCastTo<gobot::MeshInstance3D>(FindNodeByName(root, "dual_capsule__visual")), nullptr);

    // Visual-only primitive emits MeshInstance3D only (no CollisionShape3D).
    EXPECT_EQ(gobot::Object::PointerCastTo<gobot::CollisionShape3D>(FindNodeByName(root, "visual_lip")), nullptr);
    EXPECT_NE(gobot::Object::PointerCastTo<gobot::MeshInstance3D>(FindNodeByName(root, "visual_lip")), nullptr);

    // Collision-only mesh in group=3 emits CollisionShape3D only (no visual hull clutter).
    EXPECT_NE(gobot::Object::PointerCastTo<gobot::CollisionShape3D>(FindNodeByName(root, "collision_only_hull")), nullptr);
    EXPECT_EQ(FindNodeByName(root, "collision_only_hull__visual"), nullptr);

    // Debug/preview non-colliding geom in group=4 is skipped from both physics and visuals.
    EXPECT_EQ(FindNodeByName(root, "debug_preview"), nullptr);
    EXPECT_EQ(FindNodeByName(root, "debug_preview__visual"), nullptr);

    // Non-sensor named <site> is preserved as Node3D with persistent group "mjcf_site".
    auto* site_node = gobot::Object::PointerCastTo<gobot::Node3D>(FindNodeByName(root, "tool_tip"));
    ASSERT_NE(site_node, nullptr);
    EXPECT_TRUE(site_node->IsInGroup("mjcf_site"));
    EXPECT_TRUE(site_node->GetPosition().isApprox(gobot::Vector3(0.01, -0.02, 0.03), 1e-5));

    gobot::Object::Delete(root);
    std::filesystem::remove_all(fixture_dir);
}

TEST(TestResourceFormatMJCF, stages_external_mjcf_meshes_into_project_independent_of_source_xml) {
    const std::filesystem::path base_dir =
            std::filesystem::temp_directory_path() / "gobot_mjcf_s12_standalone_stage";
    const std::filesystem::path external_dir = base_dir / "external_source";
    const std::filesystem::path external_meshes = external_dir / "meshes";
    const std::filesystem::path project_dir = base_dir / "standalone_project";
    std::filesystem::remove_all(base_dir);
    std::filesystem::create_directories(external_meshes);
    std::filesystem::create_directories(project_dir);

    {
        std::ofstream mesh_out(external_meshes / "part.obj");
        mesh_out << "v 0 0 0\nv 0.2 0 0\nv 0 0.2 0\nv 0 0 0.2\n"
                 << "f 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n";
    }
    const std::filesystem::path external_xml = external_dir / "ext_bot.xml";
    {
        std::ofstream xml_out(external_xml);
        xml_out << R"(
<mujoco model="ext_bot">
  <compiler angle="radian" meshdir="meshes"/>
  <asset>
    <mesh name="part_mesh" file="part.obj"/>
  </asset>
  <worldbody>
    <body name="base_link" pos="0 0 0.3">
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="part_visual" type="mesh" mesh="part_mesh" contype="0" conaffinity="0" group="2" rgba="0.4 0.5 0.6 1"/>
      <geom name="part_box" type="box" size="0.1 0.1 0.1" group="3"/>
    </body>
  </worldbody>
</mujoco>
)";
    }

    gobot::ProjectSettings project_settings;
    project_settings.SetProjectPath(project_dir.string());
    gobot::ProjectSettings::Scope settings_scope(&project_settings);

    auto scene_loader = gobot::MakeRef<gobot::ResourceFormatLoaderScene>();
    auto mesh_loader = gobot::MakeRef<gobot::ResourceFormatLoaderMesh>();
    auto scene_saver = gobot::MakeRef<gobot::ResourceFormatSaverScene>();
    gobot::ResourceLoader::AddResourceFormatLoader(scene_loader);
    gobot::ResourceLoader::AddResourceFormatLoader(mesh_loader);
    gobot::ResourceSaver::AddResourceFormatSaver(scene_saver);

    gobot::ResourceFormatLoaderMJCF loader;
    gobot::ResourceImportFiles import_files;
    gobot::Ref<gobot::Resource> resource = loader.LoadForImport(external_xml.string(), import_files);
    ASSERT_TRUE(resource.IsValid()) << loader.GetLastError();
    ASSERT_TRUE(import_files.Commit());

    const std::filesystem::path staged_mesh = project_dir / "assets" / "ext_bot" / "part.obj";
    EXPECT_TRUE(std::filesystem::exists(staged_mesh));

    auto packed = gobot::dynamic_pointer_cast<gobot::PackedScene>(resource);
    ASSERT_TRUE(packed.IsValid());
    gobot::Node* imported_root = packed->Instantiate();
    ASSERT_NE(imported_root, nullptr);
    if (auto* robot = gobot::Object::PointerCastTo<gobot::Robot3D>(imported_root)) {
        robot->SetSourcePath("");
    }
    auto repacked = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(repacked->Pack(imported_root));
    const std::filesystem::path saved_scene = project_dir / "ext_bot.jscn";
    ASSERT_TRUE(gobot::ResourceSaver::Save(repacked, saved_scene.string()));
    gobot::Object::Delete(imported_root);

    // Delete the entire original external MJCF + mesh source directory.
    std::filesystem::remove_all(external_dir);
    ASSERT_FALSE(std::filesystem::exists(external_xml));

    // Verify saved .jscn references res://assets/ext_bot/part.obj and has zero references to external_source.
    std::ifstream scene_in(saved_scene);
    const std::string scene_text((std::istreambuf_iterator<char>(scene_in)), std::istreambuf_iterator<char>());
    EXPECT_NE(scene_text.find("res://assets/ext_bot/part.obj"), std::string::npos);
    EXPECT_EQ(scene_text.find("external_source"), std::string::npos);
    EXPECT_EQ(scene_text.find("ext_bot.xml"), std::string::npos);

    // Reload and compile to MuJoCo with zero external XML present.
    auto reloaded_scene = gobot::dynamic_pointer_cast<gobot::PackedScene>(
            gobot::ResourceLoader::Load(
                    "res://ext_bot.jscn", "PackedScene", gobot::ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(reloaded_scene.IsValid());
    gobot::Node* reloaded_root = reloaded_scene->Instantiate();
    ASSERT_NE(reloaded_root, nullptr);
    gobot::CompiledPhysicsScene compiled;
    ASSERT_TRUE(gobot::PhysicsSceneCompiler::Compile(reloaded_root, &compiled));
    gobot::PhysicsServer physics_server;
    gobot::PhysicsWorldSettings world_settings;
    world_settings.fixed_time_step = 0.002;
    auto world = physics_server.CreateWorld(gobot::PhysicsBackendType::MuJoCoCpu, world_settings);
    ASSERT_TRUE(world->Build(compiled.snapshot)) << world->GetLastError();

    gobot::ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    gobot::ResourceLoader::RemoveResourceFormatLoader(mesh_loader);
    gobot::ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    gobot::Object::Delete(reloaded_root);
    std::filesystem::remove_all(base_dir);
}

TEST(TestResourceFormatMJCF, s3_3_imports_cameras_with_poses_intrinsics_ortho_and_stereo_roundtrip) {
    const std::filesystem::path fixture_dir =
            std::filesystem::temp_directory_path() / "gobot_mjcf_s3_3_cameras_test";
    std::filesystem::remove_all(fixture_dir);
    std::filesystem::create_directories(fixture_dir);

    gobot::ProjectSettings project_settings;
    const std::filesystem::path mjcf_path = fixture_dir / "camera_bot.xml";
    {
        std::ofstream file(mjcf_path);
        file << R"(<mujoco model="camera_bot">
  <compiler angle="radian"/>
  <worldbody>
    <camera name="world_overview" pos="1.5 -2.0 1.2" xyaxes="0.8 0.6 0 -0.3 0.4 0.866" fovy="52"/>
    <body name="base_link" pos="0 0 0.5">
      <inertial pos="0 0 0" mass="5" diaginertia="0.2 0.2 0.2"/>
      <body name="head_link" pos="0 0 0.6">
        <inertial pos="0 0 0" mass="1" diaginertia="0.02 0.02 0.02"/>
        <joint name="head_yaw" type="hinge" axis="0 0 1"/>
        <camera name="head_stereo" pos="0.06 0 0.04" quat="0.5 -0.5 -0.5 0.5"
                fovy="64" resolution="1280 720" ipd="0.063"/>
      </body>
      <body name="wrist_link" pos="0.4 0.2 0.1">
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>
        <joint name="wrist_pitch" type="hinge" axis="0 1 0"/>
        <camera name="wrist_rgb" pos="0.05 0 -0.02" quat="1 0 0 0"
                resolution="640 480" sensorsize="0.0064 0.0048"
                focalpixel="500 510" principalpixel="12 -8"/>
        <camera name="ortho_top" pos="0 0 1.0" mode="fixed" projection="orthographic" fovy="1.5"/>
      </body>
    </body>
  </worldbody>
</mujoco>)";
    }

    auto mjcf_loader = gobot::MakeRef<gobot::ResourceFormatLoaderMJCF>();
    auto scene_loader = gobot::MakeRef<gobot::ResourceFormatLoaderScene>();
    auto scene_saver = gobot::MakeRef<gobot::ResourceFormatSaverScene>();
    gobot::ResourceLoader::AddResourceFormatLoader(scene_loader);
    gobot::ResourceSaver::AddResourceFormatSaver(scene_saver);

    auto resource = mjcf_loader->Load(mjcf_path.string(), {}, gobot::ResourceFormatLoader::CacheMode::Ignore);
    ASSERT_TRUE(resource.IsValid()) << mjcf_loader->GetLastError();
    auto packed = gobot::dynamic_pointer_cast<gobot::PackedScene>(resource);
    ASSERT_TRUE(packed.IsValid());

    gobot::Node* root = packed->Instantiate();
    ASSERT_NE(root, nullptr);

    auto* world_cam = gobot::Object::PointerCastTo<gobot::Camera3D>(
            root->GetNodeOrNull(gobot::NodePath("world_overview")));
    ASSERT_NE(world_cam, nullptr);
    EXPECT_NEAR(world_cam->GetFovy(), 52.0, 1.0e-4);
    EXPECT_NEAR(world_cam->GetStereoBaseline(), 0.0, 1.0e-6); // Default MJCF ipd=0.068 stays monocular
    EXPECT_TRUE(world_cam->GetCameraWorldPosition().cast<double>().isApprox(
            gobot::Vector3d(1.5, -2.0, 1.2), 1.0e-4));

    auto* head_cam = gobot::Object::PointerCastTo<gobot::Camera3D>(
            root->GetNodeOrNull(gobot::NodePath("base_link/head_yaw/head_link/head_stereo")));
    ASSERT_NE(head_cam, nullptr);
    EXPECT_NEAR(head_cam->GetFovy(), 64.0, 1.0e-4);
    EXPECT_EQ(head_cam->GetImageWidth(), 1280);
    EXPECT_EQ(head_cam->GetImageHeight(), 720);
    EXPECT_NEAR(head_cam->GetStereoBaseline(), 0.063, 1.0e-6);
    EXPECT_TRUE(head_cam->GetCameraWorldPosition().cast<double>().isApprox(
            gobot::Vector3d(0.06, 0.0, 1.14), 1.0e-4));

    auto* wrist_cam = gobot::Object::PointerCastTo<gobot::Camera3D>(
            root->GetNodeOrNull(gobot::NodePath("base_link/wrist_pitch/wrist_link/wrist_rgb")));
    ASSERT_NE(wrist_cam, nullptr);
    EXPECT_EQ(wrist_cam->GetIntrinsicsMode(), gobot::CameraIntrinsicsMode::Pinhole);
    EXPECT_EQ(wrist_cam->GetImageWidth(), 640);
    EXPECT_EQ(wrist_cam->GetImageHeight(), 480);
    EXPECT_NEAR(wrist_cam->GetFx(), 500.0, 1.0e-3);
    EXPECT_NEAR(wrist_cam->GetFy(), 510.0, 1.0e-3);
    // cx = W/2 - principalpixel_x = 320 - 12 = 308; cy = H/2 - principalpixel_y = 240 - (-8) = 248.
    EXPECT_NEAR(wrist_cam->GetCx(), 308.0, 1.0e-3);
    EXPECT_NEAR(wrist_cam->GetCy(), 248.0, 1.0e-3);
    EXPECT_NEAR(wrist_cam->GetStereoBaseline(), 0.0, 1.0e-6);

    auto* ortho_cam = gobot::Object::PointerCastTo<gobot::Camera3D>(
            root->GetNodeOrNull(gobot::NodePath("base_link/wrist_pitch/wrist_link/ortho_top")));
    ASSERT_NE(ortho_cam, nullptr);
    EXPECT_EQ(ortho_cam->GetProjectionType(), gobot::Camera3D::ProjectionType::Orthogonal);
    EXPECT_NEAR(ortho_cam->GetOrthoSize(), 1.5, 1.0e-4);

    // Save to .jscn and reload to confirm lossless persistence of all imported cameras.
    const std::filesystem::path saved_path = fixture_dir / "camera_bot.jscn";
    auto repacked = gobot::MakeRef<gobot::PackedScene>();
    ASSERT_TRUE(repacked->Pack(root));
    ASSERT_TRUE(gobot::ResourceSaver::Save(repacked, saved_path.string()));

    auto reloaded_packed = gobot::dynamic_pointer_cast<gobot::PackedScene>(
            gobot::ResourceLoader::Load(
                    saved_path.string(), "PackedScene", gobot::ResourceFormatLoader::CacheMode::Ignore));
    ASSERT_TRUE(reloaded_packed.IsValid());
    gobot::Node* reloaded_root = reloaded_packed->Instantiate();
    ASSERT_NE(reloaded_root, nullptr);
    auto* reloaded_wrist = gobot::Object::PointerCastTo<gobot::Camera3D>(
            reloaded_root->GetNodeOrNull(gobot::NodePath("base_link/wrist_pitch/wrist_link/wrist_rgb")));
    ASSERT_NE(reloaded_wrist, nullptr);
    EXPECT_EQ(reloaded_wrist->GetIntrinsicsMode(), gobot::CameraIntrinsicsMode::Pinhole);
    EXPECT_NEAR(reloaded_wrist->GetFx(), 500.0, 1.0e-3);
    EXPECT_NEAR(reloaded_wrist->GetCx(), 308.0, 1.0e-3);
    EXPECT_NEAR(reloaded_wrist->GetCy(), 248.0, 1.0e-3);

    gobot::ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    gobot::ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    gobot::Object::Delete(reloaded_root);
    gobot::Object::Delete(root);
    std::filesystem::remove_all(fixture_dir);
}

TEST(TestResourceFormatMJCF, s3_3_diagnoses_and_skips_unsupported_tracking_cameras_without_downgrading_to_fixed) {
    const std::filesystem::path fixture_dir =
            std::filesystem::temp_directory_path() / "gobot_mjcf_s3_3_tracking_cameras_test";
    std::filesystem::remove_all(fixture_dir);
    std::filesystem::create_directories(fixture_dir);

    gobot::ProjectSettings project_settings;
    const std::filesystem::path mjcf_path = fixture_dir / "tracking_cameras.xml";
    {
        std::ofstream file(mjcf_path);
        file << R"(<mujoco model="tracking_cameras_bot">
  <worldbody>
    <camera name="world_fixed" pos="1.0 -2.0 1.2" fovy="50"/>
    <camera name="cam_targetbody" pos="0.0 -2.0 1.0" mode="targetbody" target="target_box"/>
    <camera name="cam_targetbodycom" pos="0.0 -2.0 1.2" mode="targetbodycom" target="target_box"/>
    <body name="base_link" pos="0 0 0.5">
      <inertial pos="0 0 0" mass="2" diaginertia="0.05 0.05 0.05"/>
      <camera name="cam_track" pos="0.5 -1.0 0.5" mode="track"/>
      <camera name="cam_trackcom" pos="0.5 -1.0 0.7" mode="trackcom"/>
      <camera name="link_fixed" pos="0.05 0 0.1" mode="fixed" fovy="62"/>
    </body>
    <body name="target_box" pos="0.6 0 0.4">
      <inertial pos="0 0 0" mass="1" diaginertia="0.02 0.02 0.02"/>
      <geom type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
</mujoco>)";
    }

    auto mjcf_loader = gobot::MakeRef<gobot::ResourceFormatLoaderMJCF>();
    auto resource = mjcf_loader->Load(mjcf_path.string(), {}, gobot::ResourceFormatLoader::CacheMode::Ignore);
    ASSERT_TRUE(resource.IsValid()) << mjcf_loader->GetLastError();
    auto packed = gobot::dynamic_pointer_cast<gobot::PackedScene>(resource);
    ASSERT_TRUE(packed.IsValid());

    // All 4 unsupported tracking modes must produce explicit diagnostics.
    const auto& warnings = mjcf_loader->GetLastWarnings();
    ASSERT_EQ(warnings.size(), 4u);
    auto has_warning = [&](const std::string& a, const std::string& b, const std::string& c = "") {
        for (const std::string& w : warnings) {
            if (w.find(a) != std::string::npos &&
                w.find(b) != std::string::npos &&
                (c.empty() || w.find(c) != std::string::npos)) {
                return true;
            }
        }
        return false;
    };
    EXPECT_TRUE(has_warning("cam_track", "'track'"));
    EXPECT_TRUE(has_warning("cam_trackcom", "'trackcom'"));
    EXPECT_TRUE(has_warning("cam_targetbody", "'targetbody'", "target_box"));
    EXPECT_TRUE(has_warning("cam_targetbodycom", "'targetbodycom'", "target_box"));

    gobot::Node* root = packed->Instantiate();
    ASSERT_NE(root, nullptr);

    // Fixed cameras import normally.
    EXPECT_NE(gobot::Object::PointerCastTo<gobot::Camera3D>(
                      root->GetNodeOrNull(gobot::NodePath("world_fixed"))),
              nullptr);
    EXPECT_NE(gobot::Object::PointerCastTo<gobot::Camera3D>(
                      root->GetNodeOrNull(gobot::NodePath("base_link/link_fixed"))),
              nullptr);

    // Tracking cameras MUST NOT be silently imported as fixed Camera3D nodes.
    EXPECT_EQ(root->GetNodeOrNull(gobot::NodePath("cam_targetbody")), nullptr);
    EXPECT_EQ(root->GetNodeOrNull(gobot::NodePath("cam_targetbodycom")), nullptr);
    EXPECT_EQ(root->GetNodeOrNull(gobot::NodePath("base_link/cam_track")), nullptr);
    EXPECT_EQ(root->GetNodeOrNull(gobot::NodePath("base_link/cam_trackcom")), nullptr);

    std::size_t camera_count = 0;
    auto count_cameras = [&](auto&& self, const gobot::Node* node) -> void {
        if (node == nullptr) {
            return;
        }
        if (gobot::Object::PointerCastTo<gobot::Camera3D>(node) != nullptr) {
            ++camera_count;
        }
        for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
            self(self, node->GetChild(i));
        }
    };
    count_cameras(count_cameras, root);
    EXPECT_EQ(camera_count, 2u);

    // Loading a clean fixed-only MJCF clears previous warnings.
    const std::filesystem::path clean_path = fixture_dir / "fixed_only.xml";
    {
        std::ofstream file(clean_path);
        file << R"(<mujoco model="fixed_only_bot">
  <worldbody>
    <camera name="overview" pos="1 0 1" mode="fixed" fovy="55"/>
    <body name="base" pos="0 0 0.2">
      <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
    </body>
  </worldbody>
</mujoco>)";
    }
    auto clean_res = mjcf_loader->Load(clean_path.string(), {}, gobot::ResourceFormatLoader::CacheMode::Ignore);
    ASSERT_TRUE(clean_res.IsValid()) << mjcf_loader->GetLastError();
    EXPECT_TRUE(mjcf_loader->GetLastWarnings().empty());

    gobot::Object::Delete(root);
    std::filesystem::remove_all(fixture_dir);
}
#endif
