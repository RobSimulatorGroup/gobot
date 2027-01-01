/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Yingnan Wu<wuyingnan@users.noreply.github.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <gobot/core/math/geometry.hpp>
#include <gobot/core/math/mesh_validation.hpp>
#include <gobot/core/math/rigid_transform.hpp>
#include <cmath>
#include <limits>
#include <type_traits>
#include <gobot/core/io/variant_serializer.hpp>

TEST(TestGeometry, test_setter_getter) {
    using namespace gobot;
    Isometry3 isometry = Isometry3::Identity();
    auto data = isometry.GetMatrixData();
    Isometry3 test;
    test.SetMatrixData(data);
    ASSERT_EQ(isometry.matrix(), test.matrix());
}


TEST(TestGeometry, test_matrix_data_registration) {
    using namespace gobot;
    Isometry3 isometry{Isometry3::Identity()};
    auto json = gobot::VariantSerializer::VariantToJson(isometry);

    Variant test_variant((Isometry3()));
    ASSERT_TRUE(gobot::VariantSerializer::JsonToVariant(test_variant, json));
    ASSERT_EQ(test_variant.get_value<Isometry3>().matrix(), isometry.matrix());
}

TEST(TestGeometry, test_isometry) {
    using namespace gobot;
    Isometry3 isometry{Isometry3::Identity()};
    auto quaternion = isometry.GetQuaternion();
    auto euler_angle = isometry.GetEulerAngle(EulerOrder::RXYZ);
    ASSERT_FLOAT_EQ(quaternion.GetX(), 0.0);
    ASSERT_FLOAT_EQ(quaternion.GetY(), 0.0);
    ASSERT_FLOAT_EQ(quaternion.GetZ(), 0.0);
    ASSERT_FLOAT_EQ(quaternion.GetW(), 1.0);
    ASSERT_FLOAT_EQ(euler_angle.x(), 0.0);
    ASSERT_FLOAT_EQ(euler_angle.y(), 0.0);
    ASSERT_FLOAT_EQ(euler_angle.z(), 0.0);

    isometry.SetEulerAngle(Vector3{0, 0, Math_PI * 0.5}, EulerOrder::RXYZ);
    quaternion = isometry.GetQuaternion();
    euler_angle = isometry.GetEulerAngle(EulerOrder::RXYZ);
    ASSERT_FLOAT_EQ(quaternion.GetX(), 0.0);
    ASSERT_FLOAT_EQ(quaternion.GetY(), 0.0);
    ASSERT_FLOAT_EQ(quaternion.GetZ(), 0.70710671);
    ASSERT_FLOAT_EQ(quaternion.GetW(), 0.70710671);
    ASSERT_FLOAT_EQ(euler_angle.x(), 0.0);
    ASSERT_FLOAT_EQ(euler_angle.y(), 0.0);
    ASSERT_FLOAT_EQ(euler_angle.z(), Math_PI * 0.5);

    isometry.SetEulerAngle(Vector3{Math_PI * 0.5, 0.0, 0.0}, EulerOrder::RXYZ);
    quaternion = isometry.GetQuaternion();
    euler_angle = isometry.GetEulerAngle(EulerOrder::RXYZ);
    ASSERT_FLOAT_EQ(quaternion.GetX(), 0.70710671);
    ASSERT_FLOAT_EQ(quaternion.GetY(), 0.0);
    ASSERT_FLOAT_EQ(quaternion.GetZ(), 0.0);
    ASSERT_FLOAT_EQ(quaternion.GetW(), 0.70710671);
    ASSERT_FLOAT_EQ(euler_angle.x(), Math_PI * 0.5);
    ASSERT_FLOAT_EQ(euler_angle.y(), 0.0);
    ASSERT_FLOAT_EQ(euler_angle.z(), 0.0);

    isometry.SetEulerAngle(Vector3{Math_PI * 0.25, Math_PI * 0.25, Math_PI * 0.25}, EulerOrder::RXYZ);
    quaternion = isometry.GetQuaternion();
    euler_angle = isometry.GetEulerAngle(EulerOrder::RXYZ);
    ASSERT_FLOAT_EQ(quaternion.GetX(), 0.46193981);
    ASSERT_FLOAT_EQ(quaternion.GetY(), 0.19134171);
    ASSERT_FLOAT_EQ(quaternion.GetZ(), 0.46193981);
    ASSERT_FLOAT_EQ(quaternion.GetW(), 0.73253775);
    ASSERT_FLOAT_EQ(euler_angle.x(), Math_PI * 0.25);
    ASSERT_FLOAT_EQ(euler_angle.y(), Math_PI * 0.25);
    ASSERT_FLOAT_EQ(euler_angle.z(), Math_PI * 0.25);

    isometry.SetEulerAngle(Vector3{Math_PI * 0.25, -Math_PI * 0.25, Math_PI * 0.1}, EulerOrder::RZYX);
    euler_angle = isometry.GetEulerAngle(EulerOrder::RZYX);
    ASSERT_FLOAT_EQ(euler_angle.x(), Math_PI * 0.25);
    ASSERT_FLOAT_EQ(euler_angle.y(), -Math_PI * 0.25);
    ASSERT_FLOAT_EQ(euler_angle.z(), Math_PI * 0.1);

    isometry.SetEulerAngle(Vector3{Math_PI * 0.25, -Math_PI * 0.25, Math_PI * 0.1}, EulerOrder::SXYZ);
    euler_angle = isometry.GetEulerAngle(EulerOrder::SXYZ);
    ASSERT_FLOAT_EQ(euler_angle.x(), Math_PI * 0.25);
    ASSERT_FLOAT_EQ(euler_angle.y(), -Math_PI * 0.25);
    ASSERT_FLOAT_EQ(euler_angle.z(), Math_PI * 0.1);

    isometry.SetEulerAngle(Vector3{Math_PI * 0.25, -Math_PI * 0.25, Math_PI * 0.1}, EulerOrder::SZYX);
    euler_angle = isometry.GetEulerAngle(EulerOrder::SZYX);
    ASSERT_FLOAT_EQ(euler_angle.x(), Math_PI * 0.25);
    ASSERT_FLOAT_EQ(euler_angle.y(), -Math_PI * 0.25);
    ASSERT_FLOAT_EQ(euler_angle.z(), Math_PI * 0.1);

    ASSERT_EQ(isometry.GetScale(), Vector3::Ones());
}

TEST(TestGeometry, test_affine) {
    using namespace gobot;
    Affine3 affine{Affine3::Identity()};

    ASSERT_TRUE(affine.GetScale().isApprox(Vector3::Ones(), CMP_EPSILON));

    Vector3 ratio{2.0, 2.0, 2.0};
    affine.scale(ratio);
    ASSERT_TRUE(affine.GetScale().isApprox(ratio, CMP_EPSILON));

    ASSERT_TRUE(affine.Orthonormalized().linear().isApprox(Matrix3::Identity(), CMP_EPSILON));
    // The original transform is already orthogonal
    ASSERT_TRUE(affine.Orthogonalized().isApprox(affine, CMP_EPSILON));

    // Uniformly scale should not change the orientation.
    auto euler_angle = Vector3{Math_PI * 0.25, -Math_PI * 0.25, Math_PI * 0.1};
    affine.SetEulerAngleScaled(euler_angle, ratio, EulerOrder::SZYX);
    ASSERT_FLOAT_EQ(affine.GetEulerAngle(EulerOrder::SZYX).x(), euler_angle.x());
    ASSERT_FLOAT_EQ(affine.GetEulerAngle(EulerOrder::SZYX).y(), euler_angle.y());
    ASSERT_FLOAT_EQ(affine.GetEulerAngle(EulerOrder::SZYX).z(), euler_angle.z());
}

TEST(TestGeometry, affine_euler_and_quaternion_preserve_nonuniform_and_signed_scale) {
    using namespace gobot;
    const Vector3 euler_rad{DEG_TO_RAD(30.0), DEG_TO_RAD(20.0), DEG_TO_RAD(10.0)};
    const std::vector<Vector3> scales{
            {1.0, 1.0, 1.0},
            {1.0, 2.0, 3.0},
            {0.01, 5.0, 0.25},
            {-1.0, 2.0, 3.0},
            {-1.0, -2.0, 3.0},
            {-1.0, -2.0, -3.0},
            {1.0, 0.0, 3.0},
            {1.0, 0.0, 0.0},
            {0.0, 0.0, 0.0}};

    for (const EulerOrder order : {EulerOrder::SXYZ, EulerOrder::RXYZ, EulerOrder::RZYX, EulerOrder::SZYX}) {
        for (const Vector3& scale : scales) {
            Affine3 original = Affine3::Identity();
            original.translation() = Vector3{1.5, -2.5, 0.75};
            original.SetEulerAngleScaled(euler_rad, scale, order);

            const Vector3 extracted_scale = original.GetScale();
            const Vector3 extracted_euler = original.GetEulerAngle(order);
            const Quaternion extracted_quat = original.GetQuaternion();
            ASSERT_TRUE(extracted_euler.allFinite());
            ASSERT_TRUE(extracted_scale.allFinite());
            ASSERT_TRUE(std::isfinite(extracted_quat.w()) && extracted_quat.vec().allFinite());
            EXPECT_NEAR(extracted_quat.norm(), 1.0, 1.0e-5);

            Affine3 from_euler = Affine3::Identity();
            from_euler.translation() = original.translation();
            from_euler.SetEulerAngleScaled(extracted_euler, extracted_scale, order);
            EXPECT_TRUE(from_euler.matrix().isApprox(original.matrix(), 1.0e-5));

            Affine3 from_quat = Affine3::Identity();
            from_quat.translation() = original.translation();
            from_quat.SetQuaternionScaled(extracted_quat, extracted_scale);
            EXPECT_TRUE(from_quat.matrix().isApprox(original.matrix(), 1.0e-5));
        }
    }
}

TEST(TestGeometry, triangle_mesh_accepts_slender_nonzero_area_faces) {
    const std::vector<std::uint32_t> indices{0, 1, 2};
    std::string error;
    for (const gobot::RealType scale : {0.001f, 1.0f, 1000.0f}) {
        const std::vector<gobot::Vector3> vertices{
                {0.0, 0.0, 0.0}, {scale, 0.0, 0.0}, {scale, scale * 1.0e-6f, 0.0}};
        EXPECT_TRUE(gobot::ValidateTriangleMesh(vertices, indices, &error)) << error;
    }

    // A valid narrow face from the official Newton G1 torso collision mesh.
    const std::vector<gobot::Vector3> torso_vertices{
            {0.030211931094527245, -0.06183788552880287, 0.010300304740667343},
            {0.003611930413171649, -0.06184277683496475, 0.010300111025571823},
            {0.002011930337175727, -0.06184307858347893, 0.010300134308636189}};
    EXPECT_TRUE(gobot::ValidateTriangleMesh(torso_vertices, indices, &error)) << error;
}

TEST(TestGeometry, triangle_mesh_rejects_degenerate_and_nonfinite_faces) {
    const std::vector<std::uint32_t> indices{0, 1, 2};
    std::vector<gobot::Vector3> vertices{{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {2.0, 0.0, 0.0}};
    std::string error;
    EXPECT_FALSE(gobot::ValidateTriangleMesh(vertices, indices, &error));
    EXPECT_NE(error.find("non-degenerate"), std::string::npos);
    vertices[2] = vertices[1];
    EXPECT_FALSE(gobot::ValidateTriangleMesh(vertices, indices, &error));
    for (const gobot::RealType value : {std::numeric_limits<gobot::RealType>::infinity(),
                                       std::numeric_limits<gobot::RealType>::quiet_NaN()}) {
        vertices[2] = {0.0, value, 0.0};
        EXPECT_FALSE(gobot::ValidateTriangleMesh(vertices, indices, &error));
        EXPECT_NE(error.find("not finite"), std::string::npos);
    }
}

TEST(TestGeometry, math_half_pi_has_double_precision) {
    static_assert(std::is_same_v<decltype(Math_HALF_PI), double>,
                  "Math_HALF_PI must match double precision of Math_PI");
    EXPECT_LT(std::abs(Math_HALF_PI - (Math_PI * 0.5)), 1.0e-15);
    EXPECT_LT(std::abs(std::cos(Math_HALF_PI)), 1.0e-15);
    EXPECT_FLOAT_EQ(static_cast<float>(Math_HALF_PI), 1.5707963267948966f);
}

TEST(TestGeometry, rttr_registers_all_transform_types_and_round_trips_projective3d) {
    using namespace gobot;

    for (const char* name : {
                 "Quaternionf", "Quaterniond",
                 "Isometry2f", "Isometry2d", "Isometry3f", "Isometry3d",
                 "Affine2f", "Affine2d", "Affine3f", "Affine3d",
                 "Projective2f", "Projective2d", "Projective3f", "Projective3d"}) {
        const rttr::type type = rttr::type::get_by_name(name);
        ASSERT_TRUE(type.is_valid()) << "Missing RTTR registration for " << name;
    }

    const rttr::type proj3d_type = rttr::type::get<Projective3d>();
    ASSERT_TRUE(proj3d_type.is_valid());
    EXPECT_EQ(proj3d_type.get_name(), "Projective3d");
    EXPECT_TRUE(proj3d_type.get_property("matrix_data").is_valid());

    Projective3d proj3d = Projective3d::Identity();
    proj3d.matrix()(0, 3) = 1.2345678901234567;
    proj3d.matrix()(2, 3) = -0.19999999999999998;
    proj3d.matrix()(3, 2) = -1.0;
    proj3d.matrix()(3, 3) = 0.0;

    const auto json_d = VariantSerializer::VariantToJson(proj3d);
    Variant restored_d((Projective3d()));
    ASSERT_TRUE(VariantSerializer::JsonToVariant(restored_d, json_d));
    EXPECT_TRUE(restored_d.get_value<Projective3d>().matrix().isApprox(proj3d.matrix(), 1.0e-15));

    Projective3f proj3f = Projective3f::Identity();
    proj3f.matrix()(0, 3) = 0.5f;
    proj3f.matrix()(3, 2) = -1.0f;
    proj3f.matrix()(3, 3) = 0.0f;
    const auto json_f = VariantSerializer::VariantToJson(proj3f);
    Variant restored_f((Projective3f()));
    ASSERT_TRUE(VariantSerializer::JsonToVariant(restored_f, json_f));
    EXPECT_TRUE(restored_f.get_value<Projective3f>().matrix().isApprox(proj3f.matrix(), 1.0e-6f));

    Projective3 proj3 = Projective3::Identity();
    proj3.matrix()(1, 2) = static_cast<RealType>(0.25);
    proj3.matrix()(3, 2) = static_cast<RealType>(-1.0);
    const auto json_real = VariantSerializer::VariantToJson(proj3);
    Variant restored_real((Projective3()));
    ASSERT_TRUE(VariantSerializer::JsonToVariant(restored_real, json_real));
    EXPECT_TRUE(restored_real.get_value<Projective3>().matrix().isApprox(proj3.matrix(), CMP_EPSILON));
}

TEST(TestGeometry, transform_scaled_setters_support_explicit_float_and_double_types) {
    using namespace gobot;

    // Exercise both Affine3d and Affine3f regardless of active RealType build precision.
    const EulerAngled euler_d{0.3, -0.5, 0.7};
    const Vector3d scale_d{1.25, -2.5, 3.75};
    Affine3d affine_d = Affine3d::Identity();
    affine_d.SetEulerAngleScaled(euler_d, scale_d, EulerOrder::SXYZ);
    EXPECT_TRUE(affine_d.GetScale().isApprox(Vector3d{-1.25, -2.5, -3.75}, 1.0e-14));

    Affine3d pure_rot_d = Affine3d::Identity();
    pure_rot_d.SetEulerAngle(euler_d, EulerOrder::SXYZ);
    const Quaterniond quat_d = pure_rot_d.GetQuaternion();
    Affine3d from_quat_d = Affine3d::Identity();
    from_quat_d.SetQuaternionScaled(quat_d, scale_d);
    EXPECT_TRUE(from_quat_d.matrix().isApprox(affine_d.matrix(), 1.0e-14));

    const EulerAnglef euler_f{0.3f, -0.5f, 0.7f};
    const Vector3f scale_f{1.25f, -2.5f, 3.75f};
    Affine3f affine_f = Affine3f::Identity();
    affine_f.SetEulerAngleScaled(euler_f, scale_f, EulerOrder::SXYZ);
    EXPECT_TRUE(affine_f.GetScale().isApprox(Vector3f{-1.25f, -2.5f, -3.75f}, 1.0e-5f));

    Affine3f pure_rot_f = Affine3f::Identity();
    pure_rot_f.SetEulerAngle(euler_f, EulerOrder::SXYZ);
    const Quaternionf quat_f = pure_rot_f.GetQuaternion();
    Affine3f from_quat_f = Affine3f::Identity();
    from_quat_f.SetQuaternionScaled(quat_f, scale_f);
    EXPECT_TRUE(from_quat_f.matrix().isApprox(affine_f.matrix(), 1.0e-5f));
}

TEST(TestGeometry, canonicalize_near_unit_rigid_transform_respects_so3_and_1e5_boundaries) {
    using namespace gobot;

    const Matrix3d base_rot =
            (AngleAxisd(0.42, Vector3d::UnitZ()) * AngleAxisd(-0.73, Vector3d::UnitY()) *
             AngleAxisd(0.29, Vector3d::UnitX()))
                    .toRotationMatrix();
    const Vector3d translation{1.234567890123, -0.987654321098, 2.5};

    // 1. Exact double SO(3) (<= 1e-14): bit-exact fast-path passthrough.
    {
        Affine3 exact = Affine3::Identity();
        exact.linear() = base_rot;
        exact.translation() = translation;
        const Affine3 canonical = CanonicalizeNearUnitRigidTransform(exact);
        EXPECT_EQ(canonical.matrix(), exact.matrix());
        EXPECT_EQ(PolarProjectSO3IfNeeded(base_rot), base_rot);
    }

    // 2. Near-unit float32 quantization / positive <= 1e-5 boundary: projected to exact SO(3)
    //    while preserving translation bit-for-bit.
    for (const Vector3d& near_scale : {
                 Vector3d{1.0, 1.0000001192092896, 0.9999999403953552},
                 Vector3d{1.0 + 4.0e-6, 1.0, 1.0},
                 Vector3d{1.0 - 4.0e-6, 1.0, 1.0},
                 Vector3d{1.0 + 2.0e-6, 1.0 - 2.0e-6, 1.0 + 2.0e-6}}) {
        Affine3 noisy = Affine3::Identity();
        noisy.linear() = base_rot * near_scale.asDiagonal();
        noisy.translation() = translation;

        const double in_ortho_err =
                (noisy.linear().transpose() * noisy.linear() - Matrix3d::Identity()).cwiseAbs().maxCoeff();
        const double in_det_err = std::abs(noisy.linear().determinant() - 1.0);
        ASSERT_GT(std::max(in_ortho_err, in_det_err), kExactRigidOrthoTolerance);
        ASSERT_LE(in_ortho_err, kNearUnitRigidOrthoTolerance);
        ASSERT_LE(in_det_err, kNearUnitRigidOrthoTolerance);

        const Affine3 canonical = CanonicalizeNearUnitRigidTransform(noisy);
        EXPECT_EQ(canonical.translation(), translation);
        const double out_ortho_err =
                (canonical.linear().transpose() * canonical.linear() - Matrix3d::Identity()).cwiseAbs().maxCoeff();
        const double out_det_err = std::abs(canonical.linear().determinant() - 1.0);
        EXPECT_LE(out_ortho_err, kExactRigidOrthoTolerance);
        EXPECT_LE(out_det_err, kExactRigidOrthoTolerance);
        EXPECT_TRUE(canonical.linear().isApprox(base_rot, 1.0e-12));
    }

    // 3. Just outside the 1e-5 boundary (non-unit scale or shear): left bit-exact untouched
    //    so scalable nodes keep their scale and strict rigid validators fail closed.
    for (const Matrix3d& non_rigid : {
                 Matrix3d(base_rot * Vector3d{1.0 + 6.0e-6, 1.0, 1.0}.asDiagonal()),
                 Matrix3d(base_rot * Vector3d{1.0 - 6.0e-6, 1.0, 1.0}.asDiagonal()),
                 Matrix3d(base_rot * Vector3d{2.0, 2.0, 2.0}.asDiagonal()),
                 Matrix3d(base_rot * (Matrix3d() << 1.0, 2.0e-5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0).finished())}) {
        Affine3 scaled = Affine3::Identity();
        scaled.linear() = non_rigid;
        scaled.translation() = translation;
        const Affine3 result = CanonicalizeNearUnitRigidTransform(scaled);
        EXPECT_EQ(result.matrix(), scaled.matrix());
    }

    // 4. Mirrored (det < 0), singular (det == 0), and non-finite transforms: left untouched.
    for (const Matrix3d& rejected : {
                 Matrix3d(base_rot * Vector3d{1.0, 1.0, -1.0}.asDiagonal()),
                 Matrix3d(base_rot * Vector3d{1.0, 1.0, -1.0000002}.asDiagonal()),
                 Matrix3d(base_rot * Vector3d{1.0, 0.0, 1.0}.asDiagonal())}) {
        Affine3 tf = Affine3::Identity();
        tf.linear() = rejected;
        tf.translation() = translation;
        const Affine3 result = CanonicalizeNearUnitRigidTransform(tf);
        EXPECT_EQ(result.matrix(), tf.matrix());
    }

    {
        Affine3 non_finite = Affine3::Identity();
        non_finite.linear()(0, 0) = std::numeric_limits<double>::quiet_NaN();
        const Affine3 result = CanonicalizeNearUnitRigidTransform(non_finite);
        EXPECT_TRUE(std::isnan(result.linear()(0, 0)));
        EXPECT_TRUE(std::isnan(PolarProjectSO3IfNeeded(non_finite.linear())(0, 0)));
    }
    {
        Affine3 inf_tf = Affine3::Identity();
        inf_tf.linear()(1, 1) = std::numeric_limits<double>::infinity();
        const Affine3 result = CanonicalizeNearUnitRigidTransform(inf_tf);
        EXPECT_TRUE(std::isinf(result.linear()(1, 1)));
    }
}
