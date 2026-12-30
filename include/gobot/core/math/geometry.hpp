/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-2-17
 * This file is modified by Yingnan Wu, 23-2-19
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

#include <rttr/type.h>

#include <Eigen/Geometry>

#include "gobot/core/math/math_defs.hpp"
#include "gobot/core/math/matrix.hpp"
#include "gobot/core/macros.hpp"

namespace gobot {

namespace internal {
template <typename Scalar>
class Quaternion : public Eigen::Quaternion<Scalar> {
public:
    using Base = Eigen::Quaternion<Scalar>;
    using Base::Base;

    Scalar GetX() const { return this->x(); }
    Scalar GetY() const { return this->y(); }
    Scalar GetZ() const { return this->z(); }
    Scalar GetW() const { return this->w(); }

    void SetX(Scalar x) { this->x() = x; }
    void SetY(Scalar y) { this->y() = y; }
    void SetZ(Scalar z) { this->z() = z; }
    void SetW(Scalar w) { this->w() = w; }
};


template <typename Scalar>
using EulerAngle = Matrix<Scalar, 3, 1>;

template <typename Scalar>
using Position = Matrix<Scalar, 3, 1>;

template <typename Scalar, int Dim, int Mode, int Options = Eigen::AutoAlign>
class Transform: public Eigen::Transform<Scalar, Dim, Mode, Options> {
public:
    using Base = Eigen::Transform<Scalar, Dim, Mode, Options>;
    using Base::Base;

    Transform(const Eigen::Transform<Scalar, Dim, Mode, Options>& transform)
        : Eigen::Transform<Scalar, Dim, Mode, Options>(transform)
    {
    }

    std::vector<Scalar> GetMatrixData() const {
        const auto& matrix = this->matrix();
        std::vector<Scalar> data(matrix.size());
        std::copy(matrix.data(), matrix.data() + matrix.size(), data.begin());
        return data;
    }

    void SetMatrixData(const std::vector<Scalar> &data) {
        auto& matrix = this->matrix();
        if (matrix.size() != data.size()) [[unlikely]] {
            return;
        }
        std::copy(data.cbegin(), data.cend(), matrix.data());
    }

    [[nodiscard]] Matrix<Scalar, 3, 3> ExtractRotationMatrix() const {
        static_assert(Dim == 3 && (Mode == Eigen::Isometry || Mode == Eigen::Affine),
                "ExtractRotationMatrix can only called when Dim is 3");

        if constexpr (Mode == Eigen::Isometry) {
            return this->linear();
        }

        constexpr Scalar kNormEpsilon = std::is_same_v<Scalar, double>
                ? static_cast<Scalar>(1e-12)
                : static_cast<Scalar>(1e-6);

        const Matrix<Scalar, 3, 3> linear = this->linear();
        constexpr Scalar kOrthoEpsilon = std::is_same_v<Scalar, double>
                ? static_cast<Scalar>(1e-9)
                : static_cast<Scalar>(1e-5);
        if ((linear.transpose() * linear - Matrix<Scalar, 3, 3>::Identity()).cwiseAbs().maxCoeff() <= kOrthoEpsilon &&
            linear.determinant() > static_cast<Scalar>(0)) {
            return linear;
        }

        const Matrix<Scalar, 3, 1> scale = GetScale();

        Matrix<Scalar, 3, 3> rotation = Matrix<Scalar, 3, 3>::Identity();
        int valid_indices[3] = {0, 0, 0};
        int valid_count = 0;
        for (int col = 0; col < 3; ++col) {
            if (std::abs(scale[col]) > kNormEpsilon) {
                rotation.col(col) = linear.col(col) / scale[col];
                valid_indices[valid_count++] = col;
            }
        }

        if (valid_count == 0) {
            return Matrix<Scalar, 3, 3>::Identity();
        }

        auto complete_from_single_column = [&](int primary) {
            const int second = (primary + 1) % 3;
            const int third = (primary + 2) % 3;
            const Matrix<Scalar, 3, 1> u = rotation.col(primary).normalized();
            const Matrix<Scalar, 3, 1> reference =
                    std::abs(u.x()) < static_cast<Scalar>(0.9)
                            ? Matrix<Scalar, 3, 1>::UnitX()
                            : Matrix<Scalar, 3, 1>::UnitY();
            const Matrix<Scalar, 3, 1> v = (reference - u * u.dot(reference)).normalized();
            const Matrix<Scalar, 3, 1> w = u.cross(v);
            rotation.col(primary) = u;
            rotation.col(second) = v;
            rotation.col(third) = w;
        };

        auto complete_from_pair = [&](int first, int second, int third) -> bool {
            const Matrix<Scalar, 3, 1> u = rotation.col(first).normalized();
            Matrix<Scalar, 3, 1> v = rotation.col(second) - u * u.dot(rotation.col(second));
            const Scalar v_norm = v.norm();
            if (v_norm <= kNormEpsilon) {
                return false;
            }
            v /= v_norm;
            const Matrix<Scalar, 3, 1> w = u.cross(v);
            const Scalar w_norm = w.norm();
            if (w_norm <= kNormEpsilon) {
                return false;
            }
            rotation.col(first) = u;
            rotation.col(second) = v;
            rotation.col(third) = w / w_norm;
            return true;
        };

        if (valid_count == 3) {
            if (complete_from_pair(0, 1, 2)) {
                return rotation;
            }
            if (complete_from_pair(2, 0, 1)) {
                return rotation;
            }
            complete_from_single_column(0);
            return rotation;
        }

        if (valid_count == 2) {
            const int missing = 3 - valid_indices[0] - valid_indices[1];
            const int first = (missing + 1) % 3;
            const int second = (missing + 2) % 3;
            if (complete_from_pair(first, second, missing)) {
                return rotation;
            }
            complete_from_single_column(first);
            return rotation;
        }

        complete_from_single_column(valid_indices[0]);
        return rotation;
    }

    Quaternion<Scalar> GetQuaternion() const {
        static_assert(Dim == 3 && (Mode == Eigen::Isometry || Mode == Eigen::Affine),
                "GetQuaternion can only called when Dim is 3");

        return Quaternion<Scalar>(ExtractRotationMatrix());
    }

    void SetQuaternion(const Quaternion<Scalar>& quaternion) {
        static_assert(Dim == 3 && (Mode == Eigen::Isometry || Mode == Eigen::Affine),
                "SetQuaternion can only called when Dim is 3");

        this->linear() = quaternion.normalized().toRotationMatrix();
    }

    void SetQuaternionScaled(const Quaternion<Scalar> &quaternion, const Matrix<Scalar, 3, 1> &scale) {
        static_assert(Dim == 3 && Mode == Eigen::Affine, "GetEulerAngleNormalized can only called when Dim is 3");

        this->SetQuaternion(quaternion);
        this->linear() *= Eigen::Scaling(scale.x(), scale.y(), scale.z());
    }

    Scalar GetAngle() const {
        static_assert(Dim == 2 && Mode == Eigen::Isometry, "GetAngle can only called when Dim is 2");
        return Eigen::Rotation2D(this->linear()).angle();
    }

    void SetAngle(const Scalar& angle) {
        static_assert(Dim == 2 && Mode == Eigen::Isometry, "SetAngle can only called when Dim is 2");
        this->linear() = Eigen::Rotation2D(angle).toRotationMatrix();
    }

    EulerAngle<Scalar> GetEulerAngle(EulerOrder euler_order) const {
        static_assert(Dim == 3 && (Mode == Eigen::Isometry || Mode == Eigen::Affine),
                "GetEulerAngle can only called when Dim is 3");

        const Matrix<Scalar, 3, 3> rotation = ExtractRotationMatrix();
        switch (euler_order) {
            case EulerOrder::RXYZ:
                return rotation.eulerAngles(0, 1, 2);
            case EulerOrder::RYZX:
                return rotation.eulerAngles(1, 2, 0);
            case EulerOrder::RZYX:
                return rotation.eulerAngles(2, 1, 0);
            case EulerOrder::RXZY:
                return rotation.eulerAngles(0, 2, 1);
            case EulerOrder::RXZX:
                return rotation.eulerAngles(0, 2, 0);
            case EulerOrder::RYXZ:
                return rotation.eulerAngles(1, 0, 2);
            case EulerOrder::SXYZ: {
                auto euler_angle = rotation.eulerAngles(2, 1, 0);
                std::swap(euler_angle[0], euler_angle[2]);
                return euler_angle;
            }
            case EulerOrder::SYZX: {
                auto euler_angle = rotation.eulerAngles(0, 2, 1);
                std::swap(euler_angle[0], euler_angle[2]);
                return euler_angle;
            }
            case EulerOrder::SZYX: {
                auto euler_angle = rotation.eulerAngles(0, 1, 2);
                std::swap(euler_angle[0], euler_angle[2]);
                return euler_angle;
            }
            case EulerOrder::SXZY: {
                auto euler_angle = rotation.eulerAngles(1, 2, 0);
                std::swap(euler_angle[0], euler_angle[2]);
                return euler_angle;
            }
            case EulerOrder::SXZX: {
                auto euler_angle = rotation.eulerAngles(0, 2, 0);
                std::swap(euler_angle[0], euler_angle[2]);
                return euler_angle;
            }
            case EulerOrder::SYXZ: {
                auto euler_angle = rotation.eulerAngles(2, 0, 1);
                std::swap(euler_angle[0], euler_angle[2]);
                return euler_angle;
            }
        }
        // never go here
        return {};
    }

    void SetEulerAngle(const EulerAngle<Scalar>& angles, EulerOrder euler_order) {
        static_assert(Dim == 3 && (Mode == Eigen::Isometry || Eigen::Affine),
                "SetEulerAngle can only called when Dim is 3");

        static auto unit_x = Matrix<Scalar, 3, 1>::UnitX();
        static auto unit_y = Matrix<Scalar, 3, 1>::UnitY();
        static auto unit_z = Matrix<Scalar, 3, 1>::UnitZ();
        switch (euler_order) {
            case EulerOrder::RXYZ:
                this->linear() = (Eigen::AngleAxis<Scalar>(angles.x(), unit_x) *
                        Eigen::AngleAxis<Scalar>(angles.y(), unit_y) *
                        Eigen::AngleAxis<Scalar>(angles.z(), unit_z)).toRotationMatrix();
                break;
            case EulerOrder::RYZX:
                this->linear() = Eigen::AngleAxis<Scalar>(angles.x(), unit_y) *
                        Eigen::AngleAxis<Scalar>(angles.y(), unit_z) *
                        Eigen::AngleAxis<Scalar>(angles.z(), unit_x).toRotationMatrix();
                break;
            case EulerOrder::RZYX:
                this->linear() = Eigen::AngleAxis<Scalar>(angles.x(), unit_z) *
                        Eigen::AngleAxis<Scalar>(angles.y(), unit_y) *
                        Eigen::AngleAxis<Scalar>(angles.z(), unit_x).toRotationMatrix();
                break;
            case EulerOrder::RXZY:
                this->linear() = Eigen::AngleAxis<Scalar>(angles.x(), unit_x) *
                        Eigen::AngleAxis<Scalar>(angles.y(), unit_z) *
                        Eigen::AngleAxis<Scalar>(angles.z(), unit_y).toRotationMatrix();
                break;
            case EulerOrder::RXZX:
                this->linear() = Eigen::AngleAxis<Scalar>(angles.x(), unit_x) *
                        Eigen::AngleAxis<Scalar>(angles.y(), unit_z) *
                        Eigen::AngleAxis<Scalar>(angles.z(), unit_x).toRotationMatrix();
                break;
            case EulerOrder::RYXZ:
                this->linear() = Eigen::AngleAxis<Scalar>(angles.x(), unit_y) *
                        Eigen::AngleAxis<Scalar>(angles.y(), unit_x) *
                        Eigen::AngleAxis<Scalar>(angles.z(), unit_z).toRotationMatrix();
                break;
            case EulerOrder::SXYZ:
                this->linear() = Eigen::AngleAxis<Scalar>(angles.z(), unit_z) *
                        Eigen::AngleAxis<Scalar>(angles.y(), unit_y) *
                        Eigen::AngleAxis<Scalar>(angles.x(), unit_x).toRotationMatrix();
                break;
            case EulerOrder::SYZX:
                this->linear() = Eigen::AngleAxis<Scalar>(angles.z(), unit_x) *
                        Eigen::AngleAxis<Scalar>(angles.y(), unit_z) *
                        Eigen::AngleAxis<Scalar>(angles.x(), unit_y).toRotationMatrix();
                break;
            case EulerOrder::SZYX:
                this->linear() = Eigen::AngleAxis<Scalar>(angles.z(), unit_x) *
                        Eigen::AngleAxis<Scalar>(angles.y(), unit_y) *
                        Eigen::AngleAxis<Scalar>(angles.x(), unit_z).toRotationMatrix();
                break;
            case EulerOrder::SXZY:
                this->linear() = Eigen::AngleAxis<Scalar>(angles.z(), unit_y) *
                        Eigen::AngleAxis<Scalar>(angles.y(), unit_z) *
                        Eigen::AngleAxis<Scalar>(angles.x(), unit_x).toRotationMatrix();
                break;
            case EulerOrder::SXZX:
                this->linear() = Eigen::AngleAxis<Scalar>(angles.z(), unit_x) *
                        Eigen::AngleAxis<Scalar>(angles.y(), unit_z) *
                        Eigen::AngleAxis<Scalar>(angles.x(), unit_x).toRotationMatrix();
                break;
            case EulerOrder::SYXZ:
                this->linear() = Eigen::AngleAxis<Scalar>(angles.z(), unit_z) *
                        Eigen::AngleAxis<Scalar>(angles.y(), unit_x) *
                        Eigen::AngleAxis<Scalar>(angles.x(), unit_y).toRotationMatrix();
                break;
        }
    }
    
    void SetEulerAngleScaled(const EulerAngle<Scalar> &angles, const Matrix<Scalar, 3, 1> &scale, EulerOrder euler_order) {
        static_assert(Dim == 3 && Mode == Eigen::Affine, "GetEulerAngleNormalized can only called when Dim is 3");

        this->SetEulerAngle(angles, euler_order);
        this->linear() *= Eigen::Scaling(scale.x(), scale.y(), scale.z());
    }

    /**
     * @brief Assuming for an Affine transform, M = R.S (R is rotation and S is scaling).
     *  The method is used to extract the scaling factors with their signs as a vector, e.g <s1, s2, s3>,
     *  which resembles the scaling S,
     *                      [ s1,  0,  0 ]
     *                      [  0, s2,  0 ]
     *                      [  0,  0, s3 ]
     *  Note:
     *  With a transformation matrix M (Isometry/Affine),
     *                      [ a, b, c, d ]
     *                      [ e, f, g, h ]
     *                      [ i, j, k, l ]
     *                      [ 0, 0, 0, 1 ]
     *  The scaling vector s becomes,
     *                      s1 = || <a, e, i> ||
     *                      s2 = || <b, f, j> ||
     *                      s3 = || <c, g, k> ||
     *
     * @return a scaling vector depending on the dimension.
     */
    [[nodiscard]] Matrix<Scalar, Dim, 1> GetScale() const {
        static_assert(Mode == Eigen::Isometry || Mode == Eigen::Affine,
                "GetScaleAbs works for Isometry and Affine");

        const int sign = this->linear().determinant() < static_cast<Scalar>(0) ? -1 : 1;
        if (Mode == Eigen::Isometry) {
            return sign * Matrix<Scalar, Dim, 1>::Ones();
        }

        Matrix<Scalar, Dim, 1> v;
        for (auto col = 0; col < Dim; ++ col) {
            v[col] = this->linear().template block<Dim, 1>(0, col).norm();
        }

        return sign * v;
    }

    /**
     * @brief Gram-Schmidt Process. The linear part is changed.
     *  Note:
     *  With a 3x3 matrix, the process could be as follows,
     *              x = col(0), y = col(1), z = col(2)
     *              step1. x.normalize()
     *              step2. y = y - x * (x.dot(y)), y.normalize()
     *              step3. z = z - (x * (x.dot(z))) - (y * (y.dot(z))), z.normalize()
     */
    void Orthonormalize() {
        this->linear().col(0).normalize();
        for (auto i = 1; i < Dim; ++ i) {
            for (int j = 0; j < i; ++ j) {
                this->linear().col(i) -=
                        this->linear().col(j) * (this->linear().col(j)).dot(this->linear().col(i));
            }
            this->linear().col(i).normalize();
        }
    }

    /**
     * @brief See Orthonormalize. The original transform is reserved.
     *
     * @return an orthonormalized transform depending on the dimension.
     */
    Transform Orthonormalized() const {
        Transform tf = *this;
        tf.Orthonormalize();
        return tf;
    }

    void Orthogonalize() {
        static_assert(Mode == Eigen::Isometry || Mode == Eigen::Affine,
                      "Orthogonalize works for Isometry and Affine");

        Matrix<Scalar, Dim, 1> s = GetScale();
        Orthonormalize();
        this->scale(s);
    }

    Transform Orthogonalized() const {
        Transform tf = *this;
        tf.Orthogonalize();
        return tf;
    }
};

}  // end of namespace internal


using AngleAxisd = Eigen::AngleAxisd;
using AngleAxisf = Eigen::AngleAxisf;

using Quaterniond = internal::Quaternion<double>;
using Quaternionf = internal::Quaternion<float>;

using EulerAngled = internal::EulerAngle<double>;
using EulerAnglef = internal::EulerAngle<float>;

using Isometry2d = internal::Transform<double, 2, Eigen::Isometry>;
using Isometry2f = internal::Transform<float, 2, Eigen::Isometry>;
using Isometry3d = internal::Transform<double, 3, Eigen::Isometry>;
using Isometry3f = internal::Transform<float, 3, Eigen::Isometry>;

using Affine2d = internal::Transform<double, 2, Eigen::Affine>;
using Affine2f = internal::Transform<float, 2, Eigen::Affine>;
using Affine3d = internal::Transform<double, 3, Eigen::Affine>;
using Affine3f = internal::Transform<float, 3, Eigen::Affine>;

using Projective2d = internal::Transform<double, 2, Eigen::Projective>;
using Projective2f = internal::Transform<float, 2, Eigen::Projective>;
using Projective3d = internal::Transform<double, 3, Eigen::Projective>;
using Projective3f = internal::Transform<float, 3, Eigen::Projective>;


using AngleAxis = Eigen::AngleAxis<RealType>;

using Quaternion = internal::Quaternion<RealType>;

using EulerAngle = internal::EulerAngle<RealType>;

using Isometry2 = internal::Transform<RealType, 2, Eigen::Isometry>;
using Isometry3 = internal::Transform<RealType, 3, Eigen::Isometry>;

using Affine2 = internal::Transform<RealType, 2, Eigen::Affine>;
using Affine3 = internal::Transform<RealType, 3, Eigen::Affine>;

using Projective2 = internal::Transform<RealType, 2, Eigen::Projective>;
using Projective3 = internal::Transform<RealType, 3, Eigen::Projective>;

}  // namespace gobot

namespace rttr::detail {
// Remark: If we didn't explict list all types, the clion will raise a error, but the build(gcc-10) is fine.
#define GOBOT_GEOMETRY_MAKE_FIXED_RTTR(Name, Type)                         \
template<>                                                                 \
struct template_type_trait<gobot::Name> : std::true_type {                 \
    static std::vector<::rttr::type> get_template_arguments() {            \
        return {::rttr::type::get<Type>() }; }                             \
};

GOBOT_GEOMETRY_MAKE_FIXED_RTTR(Isometry2d, double);
GOBOT_GEOMETRY_MAKE_FIXED_RTTR(Isometry3d, double);
GOBOT_GEOMETRY_MAKE_FIXED_RTTR(Isometry2f, float);
GOBOT_GEOMETRY_MAKE_FIXED_RTTR(Isometry3f, float);

GOBOT_GEOMETRY_MAKE_FIXED_RTTR(Affine2d , double);
GOBOT_GEOMETRY_MAKE_FIXED_RTTR(Affine3d, double);
GOBOT_GEOMETRY_MAKE_FIXED_RTTR(Affine2f, float);
GOBOT_GEOMETRY_MAKE_FIXED_RTTR(Affine3f, float);

GOBOT_GEOMETRY_MAKE_FIXED_RTTR(Projective2d , double);
GOBOT_GEOMETRY_MAKE_FIXED_RTTR(Projective3d, double);
GOBOT_GEOMETRY_MAKE_FIXED_RTTR(Projective2f, float);
GOBOT_GEOMETRY_MAKE_FIXED_RTTR(Projective3f, float);

}  // end of namespace rttr::detail
