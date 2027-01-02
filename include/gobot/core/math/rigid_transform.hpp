/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cmath>

#include <Eigen/SVD>

#include "gobot/core/math/geometry.hpp"

namespace gobot {

// Absorb only float32 serialization / chaining rounding noise on rigid-body frames
// (1 ULP of float32 scale = 1.192e-7 => |M^T M - I| ~ 2.38e-7, |det(M) - 1| ~ 3.58e-7)
// via exact SO(3) polar projection (SVD). Already-exact double SO(3) matrices (<= 1e-14)
// pass through unchanged; genuine non-unit scales (> 1e-5, e.g. Terrain3D, DeformableBody3D,
// or user-authored scaling/mirroring) are left untouched so scalable nodes keep their scale
// and rigid-body validators fail closed.
inline constexpr double kExactRigidOrthoTolerance = 1.0e-14;
inline constexpr double kNearUnitRigidOrthoTolerance = 1.0e-5;

inline Matrix3d PolarProjectSO3(const Matrix3d& rot) {
    Eigen::JacobiSVD<Matrix3d> svd(rot, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Matrix3d projected = svd.matrixU() * svd.matrixV().transpose();
    if (projected.determinant() < 0.0) {
        Matrix3d u = svd.matrixU();
        u.col(2) *= -1.0;
        projected = u * svd.matrixV().transpose();
    }
    return projected;
}

inline Matrix3d PolarProjectSO3IfNeeded(const Matrix3d& rot) {
    if (!rot.allFinite()) {
        return rot;
    }
    const double ortho_err = (rot.transpose() * rot - Matrix3d::Identity()).cwiseAbs().maxCoeff();
    const double det_err = std::abs(rot.determinant() - 1.0);
    if (!std::isfinite(ortho_err) || !std::isfinite(det_err)) {
        return rot;
    }
    if (ortho_err <= kExactRigidOrthoTolerance && det_err <= kExactRigidOrthoTolerance) {
        return rot;
    }
    return PolarProjectSO3(rot);
}

inline Affine3 CanonicalizeNearUnitRigidTransform(const Affine3& transform) {
    const Matrix3d linear = transform.linear();
    if (!linear.allFinite()) {
        return transform;
    }
    const double det = linear.determinant();
    if (!std::isfinite(det) || det <= 0.0) {
        return transform;
    }
    const double ortho_err = (linear.transpose() * linear - Matrix3d::Identity()).cwiseAbs().maxCoeff();
    const double det_err = std::abs(det - 1.0);
    if (!std::isfinite(ortho_err) || !std::isfinite(det_err)) {
        return transform;
    }
    if (ortho_err <= kExactRigidOrthoTolerance && det_err <= kExactRigidOrthoTolerance) {
        return transform;
    }
    if (ortho_err > kNearUnitRigidOrthoTolerance || det_err > kNearUnitRigidOrthoTolerance) {
        return transform;
    }
    const Matrix3d projected = PolarProjectSO3(linear);
    if (!projected.allFinite()) {
        return transform;
    }
    Affine3 canonical = transform;
    canonical.linear() = projected;
    return canonical;
}

} // namespace gobot
