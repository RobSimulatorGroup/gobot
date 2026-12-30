/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Yingnan Wu<wuyingnan@users.noreply.github.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <cmath>
#include <gobot/log.hpp>
#include <gobot/core/math/matrix.hpp>
#include <gobot/core/io/variant_serializer.hpp>

TEST(TestMatrix, test_setter_getter) {
    using namespace gobot;
    Matrix3 matrix2{Eigen::Matrix3<RealType>::Random()};
    Matrix3 matrix{Matrix3::Random()};
    auto data = matrix.GetMatrixData();
    Matrix3 test;
    test.SetMatrixData(data);
    ASSERT_EQ(matrix, test);
}

TEST(TestMatrix, test_matrix_data_registration) {
    using namespace gobot;
    Matrix3 matrix{Eigen::Matrix3<RealType>::Random()};
    auto json = gobot::VariantSerializer::VariantToJson(matrix);

    Variant test_variant((Matrix3()));
    ASSERT_TRUE(gobot::VariantSerializer::JsonToVariant(test_variant, json));
    ASSERT_EQ(test_variant.get_value<Matrix3>(), matrix);
}


TEST(TestMatrix, test_look_at) {
    using namespace gobot;
    auto view = Matrix4f::LookAt(Vector3f(1.0, 2.0, 3.0),
                                Vector3f(0.0, 0.0, 0.0),
                                Vector3f(0.0, 0.0, 1.0));

    float data[16];
//    bx::mtxLookAt(reinterpret_cast<float *>(&data), {1.0f, 2.0f, 3.0f}, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, bx::Handedness::Enum::Right);
//
//    for (int i = 0; i < 16 ; i++) {
//        ASSERT_FLOAT_EQ(data[i], view.data()[i]);
//    }
}

TEST(TestMatrix, test_ortho) {
    using namespace gobot;
    auto ortho = Matrix4::Ortho(-1.0, 1.0, -1.0, 1.0, 0.1, 1.0);

    float data[16];
//    bx::mtxOrtho(reinterpret_cast<float *>(&data), -1.0, 1.0, -1.0, 1.0, 0.1, 1.0, 0.0, true, bx::Handedness::Enum::Right);
//    for (int i = 0; i < 16 ; i++) {
//        ASSERT_FLOAT_EQ(data[i], ortho.data()[i]);
//    }
}

TEST(TestMatrix, test_perspective) {
    using namespace gobot;
    auto perspective = Matrix4::Perspective(45, 1.0, 0.1, 1.0);

    float data[16];
//    bx::mtxProj(reinterpret_cast<float *>(&data), 45, 1.0, 0.1, 1.0, true,bx::Handedness::Enum::Right);
//    for (int i = 0; i < 16 ; i++) {
//        ASSERT_FLOAT_EQ(data[i], perspective.data()[i]);
//    }
}

TEST(TestMatrix, perspective_preserves_scalar_precision_for_double_and_float) {
    using namespace gobot;

    constexpr double fovy_d = 60.0;
    constexpr double aspect_d = 1.5;
    constexpr double near_d = 0.1;
    constexpr double far_d = 100.0;
    const double expected_c = 1.0 / std::tan(fovy_d * (Math_PI / 360.0));
    const double expected_recip = 1.0 / (near_d - far_d);

    const Matrix4d proj_rh_d = Matrix4d::Perspective(fovy_d, aspect_d, near_d, far_d, Handedness::Right);
    EXPECT_NEAR(proj_rh_d(0, 0), expected_c / aspect_d, 1.0e-14);
    EXPECT_NEAR(proj_rh_d(1, 1), expected_c, 1.0e-14);
    EXPECT_NEAR(proj_rh_d(2, 2), (near_d + far_d) * expected_recip, 1.0e-14);
    EXPECT_NEAR(proj_rh_d(2, 3), 2.0 * near_d * far_d * expected_recip, 1.0e-14);
    EXPECT_DOUBLE_EQ(proj_rh_d(3, 2), -1.0);

    const Matrix4d proj_lh_d = Matrix4d::Perspective(fovy_d, aspect_d, near_d, far_d, Handedness::Left);
    EXPECT_NEAR(proj_lh_d(2, 2), -(near_d + far_d) * expected_recip, 1.0e-14);
    EXPECT_DOUBLE_EQ(proj_lh_d(3, 2), 1.0);

    const Matrix4f proj_rh_f = Matrix4f::Perspective(60.0f, 1.5f, 0.1f, 100.0f, Handedness::Right);
    EXPECT_NEAR(proj_rh_f(0, 0), static_cast<float>(expected_c / aspect_d), 1.0e-6f);
    EXPECT_NEAR(proj_rh_f(1, 1), static_cast<float>(expected_c), 1.0e-6f);
    EXPECT_FLOAT_EQ(proj_rh_f(3, 2), -1.0f);
}
