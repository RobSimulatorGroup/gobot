#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>

#include <gobot/core/config/project_setting.hpp>
#include <gobot/core/io/resource_format_mjcf.hpp>
#include <gobot/core/io/resource_format_scene.hpp>
#include <gobot/core/io/resource_loader.hpp>
#include <gobot/core/io/resource_saver.hpp>
#include <gobot/physics/physics_server.hpp>
#include <gobot/physics/physics_scene_compiler.hpp>
#include <gobot/core/io/resource_format_urdf.hpp>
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
#include <gobot/scene/resources/material.hpp>
#include <gobot/scene/resources/packed_scene.hpp>
#include <gobot/scene/robot_3d.hpp>
#include <gobot/scene/sensor_3d.hpp>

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
    EXPECT_NE(artifact.content.find("solreflimit=\"-2500 -100\""), std::string::npos);

    EXPECT_NE(artifact.content.find("solreflimit=\"0.03 0.8\""), std::string::npos);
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
    <joint name="jaw_linkage" joint1="counter_jaw_joint" joint2="moving_jaw_joint" polycoef="0.005 1 0 0 0"/>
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

    gobot::ResourceLoader::RemoveResourceFormatLoader(scene_loader);
    gobot::ResourceSaver::RemoveResourceFormatSaver(scene_saver);
    gobot::Object::Delete(reloaded_root);
    gobot::Object::Delete(imported_root);
    std::filesystem::remove_all(fixture_dir);
}
