/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/core/camera_types.hpp"

#include <algorithm>
#include <cmath>

namespace gobot {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kDegToRad = kPi / 180.0;
constexpr double kRadToDeg = 180.0 / kPi;

bool IsFiniteMatrix4d(const Matrix4d& m) {
    return m.allFinite();
}

} // namespace

const char* ToString(CameraOpticalFrame frame) {
    switch (frame) {
        case CameraOpticalFrame::OpenGL:
            return "opengl";
        case CameraOpticalFrame::OpenCV:
            return "opencv";
    }
    return "opengl";
}

const char* ToString(CameraIntrinsicsMode mode) {
    switch (mode) {
        case CameraIntrinsicsMode::FieldOfView:
            return "field_of_view";
        case CameraIntrinsicsMode::Pinhole:
            return "pinhole";
    }
    return "field_of_view";
}

const char* ToString(StereoEye eye) {
    switch (eye) {
        case StereoEye::Left:
            return "left";
        case StereoEye::Right:
            return "right";
    }
    return "left";
}

Matrix3d CameraOpticalRotationFromGL(CameraOpticalFrame frame) {
    Matrix3d r = Matrix3d::Identity();
    if (frame == CameraOpticalFrame::OpenCV) {
        r(1, 1) = -1.0;
        r(2, 2) = -1.0;
    }
    return r;
}

Matrix4d OrthonormalizeRigidTransform(const Matrix4d& transform) {
    Matrix4d result = Matrix4d::Identity();
    if (!IsFiniteMatrix4d(transform)) {
        return result;
    }

    const Matrix3d linear = transform.block<3, 3>(0, 0);
    const Matrix3d rtr = linear.transpose() * linear;
    const double ortho_err = (rtr - Matrix3d::Identity()).cwiseAbs().maxCoeff();
    const double det = linear.determinant();
    Matrix3d rotation = Matrix3d::Identity();
    if (ortho_err <= 1.0e-12 && det > 0.5) {
        rotation = linear;
    } else {
        // Gram-Schmidt starting from the optical Z axis (col 2), then X (col 0), then Y (col 1).
        Vector3d col2 = linear.col(2);
        const double norm2 = col2.norm();
        if (norm2 > 1.0e-12) {
            col2 /= norm2;
        } else {
            col2 = Vector3d::UnitZ();
        }

        Vector3d col0 = linear.col(0) - linear.col(0).dot(col2) * col2;
        double norm0 = col0.norm();
        if (norm0 <= 1.0e-12) {
            const Vector3d fallback = std::abs(col2.x()) < 0.9 ? Vector3d::UnitX() : Vector3d::UnitY();
            col0 = fallback.cross(col2);
            norm0 = col0.norm();
        }
        col0 /= norm0;

        Vector3d col1 = col2.cross(col0);
        const double norm1 = col1.norm();
        if (norm1 > 1.0e-12) {
            col1 /= norm1;
        } else {
            col1 = Vector3d::UnitY();
        }

        rotation.col(0) = col0;
        rotation.col(1) = col1;
        rotation.col(2) = col2;
    }

    result.block<3, 3>(0, 0) = rotation;
    result.block<3, 1>(0, 3) = transform.block<3, 1>(0, 3);
    return result;
}

Matrix4d RigidTransformInverse(const Matrix4d& transform) {
    const Matrix4d rigid = OrthonormalizeRigidTransform(transform);
    const Matrix3d rt = rigid.block<3, 3>(0, 0).transpose();
    const Vector3d t = rigid.block<3, 1>(0, 3);
    Matrix4d inv = Matrix4d::Identity();
    inv.block<3, 3>(0, 0) = rt;
    inv.block<3, 1>(0, 3) = -(rt * t);
    return inv;
}

bool CameraIntrinsics::IsValid() const {
    return width > 0 && height > 0 &&
           std::isfinite(fx) && fx > 0.0 &&
           std::isfinite(fy) && fy > 0.0 &&
           std::isfinite(cx) &&
           std::isfinite(cy) &&
           std::isfinite(z_near) && z_near > 0.0 &&
           std::isfinite(z_far) && z_far > z_near &&
           std::isfinite(fov_y_deg) && fov_y_deg > 0.0 && fov_y_deg < 180.0;
}

Matrix3d CameraIntrinsics::KMatrix() const {
    Matrix3d k = Matrix3d::Identity();
    k(0, 0) = fx;
    k(1, 1) = fy;
    k(0, 2) = cx;
    k(1, 2) = cy;
    return k;
}

CameraIntrinsics CameraIntrinsics::ScaledTo(int target_width, int target_height) const {
    if (target_width <= 0 || target_height <= 0 ||
        (target_width == width && target_height == height)) {
        return *this;
    }
    if (width <= 0 || height <= 0) {
        return FromFovY(target_width, target_height, fov_y_deg, z_near, z_far, optical_frame);
    }

    CameraIntrinsics scaled = *this;
    const double sx = static_cast<double>(target_width) / static_cast<double>(width);
    const double sy = static_cast<double>(target_height) / static_cast<double>(height);
    scaled.width = target_width;
    scaled.height = target_height;
    scaled.fx = fx * sx;
    scaled.fy = fy * sy;
    scaled.cx = cx * sx;
    scaled.cy = cy * sy;
    return scaled;
}

Matrix4 CameraIntrinsics::PerspectiveProjectionMatrix() const {
    const double w = static_cast<double>(std::max(width, 1));
    const double h = static_cast<double>(std::max(height, 1));
    const double safe_near = std::isfinite(z_near) && z_near > 1.0e-6 ? z_near : 0.05;
    const double safe_far = std::isfinite(z_far) && z_far > safe_near + 1.0e-4
                                    ? z_far
                                    : safe_near + 1.0;

    double eff_fx = fx;
    double eff_fy = fy;
    double eff_cx = cx;
    double eff_cy = cy;
    if (!std::isfinite(eff_fx) || eff_fx <= 0.0 || !std::isfinite(eff_fy) || eff_fy <= 0.0 ||
        !std::isfinite(eff_cx) || !std::isfinite(eff_cy)) {
        const double clamped_fovy = std::clamp(
                std::isfinite(fov_y_deg) ? fov_y_deg : 75.0, 1.0, 179.0);
        eff_fy = (0.5 * h) / std::tan(0.5 * clamped_fovy * kDegToRad);
        eff_fx = eff_fy;
        eff_cx = 0.5 * w;
        eff_cy = 0.5 * h;
    }

    const double recip = 1.0 / (safe_near - safe_far);
    Matrix4d proj_d = Matrix4d::Zero();
    proj_d(0, 0) = (2.0 * eff_fx) / w;
    proj_d(0, 2) = 1.0 - (2.0 * eff_cx) / w;
    proj_d(1, 1) = (2.0 * eff_fy) / h;
    proj_d(1, 2) = (2.0 * eff_cy) / h - 1.0;
    proj_d(2, 2) = (safe_near + safe_far) * recip;
    proj_d(2, 3) = 2.0 * safe_near * safe_far * recip;
    proj_d(3, 2) = -1.0;

    return proj_d.cast<RealType>();
}

CameraIntrinsics CameraIntrinsics::FromFovY(int width,
                                            int height,
                                            double fov_y_deg,
                                            double z_near,
                                            double z_far,
                                            CameraOpticalFrame optical_frame) {
    CameraIntrinsics result;
    result.width = std::max(width, 1);
    result.height = std::max(height, 1);
    result.z_near = std::isfinite(z_near) && z_near > 0.0 ? z_near : 0.05;
    result.z_far = std::isfinite(z_far) && z_far > result.z_near ? z_far : result.z_near + 1.0;
    result.fov_y_deg = std::clamp(std::isfinite(fov_y_deg) ? fov_y_deg : 75.0, 1.0e-3, 179.999);
    result.optical_frame = optical_frame;

    const double fy = (0.5 * static_cast<double>(result.height)) /
                      std::tan(0.5 * result.fov_y_deg * kDegToRad);
    result.fx = fy;
    result.fy = fy;
    result.cx = 0.5 * static_cast<double>(result.width);
    result.cy = 0.5 * static_cast<double>(result.height);
    return result;
}

CameraIntrinsics CameraIntrinsics::FromPinhole(int width,
                                               int height,
                                               double fx,
                                               double fy,
                                               double cx,
                                               double cy,
                                               double z_near,
                                               double z_far,
                                               CameraOpticalFrame optical_frame) {
    CameraIntrinsics result;
    result.width = std::max(width, 1);
    result.height = std::max(height, 1);
    result.fx = fx;
    result.fy = fy;
    result.cx = cx;
    result.cy = cy;
    result.z_near = z_near;
    result.z_far = z_far;
    result.optical_frame = optical_frame;
    if (std::isfinite(fy) && fy > 0.0) {
        result.fov_y_deg = 2.0 * std::atan2(0.5 * static_cast<double>(result.height), fy) * kRadToDeg;
    } else {
        result.fov_y_deg = 75.0;
    }
    return result;
}

bool CameraExtrinsics::IsValid() const {
    return IsFiniteMatrix4d(world_from_camera_gl) &&
           IsFiniteMatrix4d(world_from_optical) &&
           IsFiniteMatrix4d(world_from_opencv) &&
           IsFiniteMatrix4d(view_gl) &&
           world_position.allFinite();
}

CameraExtrinsics CameraExtrinsics::FromWorldOpticalTransform(const Matrix4d& world_from_optical,
                                                             CameraOpticalFrame optical_frame) {
    CameraExtrinsics result;
    result.optical_frame = optical_frame;
    result.world_from_optical = OrthonormalizeRigidTransform(world_from_optical);
    result.world_position = result.world_from_optical.block<3, 1>(0, 3);

    Matrix4d optical_to_gl = Matrix4d::Identity();
    optical_to_gl.block<3, 3>(0, 0) = CameraOpticalRotationFromGL(optical_frame);
    result.world_from_camera_gl = result.world_from_optical * optical_to_gl;

    Matrix4d gl_to_cv = Matrix4d::Identity();
    gl_to_cv.block<3, 3>(0, 0) = CameraOpticalRotationFromGL(CameraOpticalFrame::OpenCV);
    result.world_from_opencv = result.world_from_camera_gl * gl_to_cv;

    result.view_gl = RigidTransformInverse(result.world_from_camera_gl);
    return result;
}

} // namespace gobot
