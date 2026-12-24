/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-2-28
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/camera_3d.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/rendering/render_server.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace gobot {

namespace {

constexpr std::size_t kInlineTransformDepth = 64;

Affine3 ResolveDetachedNodeWorldTransform(const Node3D* node) {
    if (node == nullptr) {
        return Affine3::Identity();
    }
    if (node->IsInsideTree()) {
        return node->GetGlobalTransform();
    }

    std::array<const Node3D*, kInlineTransformDepth> inline_chain{};
    std::size_t inline_count = 0;
    std::vector<const Node3D*> overflow_chain;
    for (const Node3D* current = node; current != nullptr; current = current->GetParentNode3D()) {
        if (inline_count < kInlineTransformDepth) {
            inline_chain[inline_count++] = current;
        } else {
            if (overflow_chain.empty()) {
                overflow_chain.assign(inline_chain.begin(), inline_chain.end());
            }
            overflow_chain.push_back(current);
        }
    }

    Affine3 world = Affine3::Identity();
    if (!overflow_chain.empty()) {
        for (auto it = overflow_chain.rbegin(); it != overflow_chain.rend(); ++it) {
            world = world * (*it)->GetTransform();
        }
    } else {
        for (std::size_t i = inline_count; i > 0; --i) {
            world = world * inline_chain[i - 1]->GetTransform();
        }
    }
    return world;
}

bool IsFiniteVec3(const Vector3& value) {
    return std::isfinite(value.x()) && std::isfinite(value.y()) && std::isfinite(value.z());
}

} // namespace

Camera3D::Camera3D() = default;

void Camera3D::SetFovy(const RealType& fovy) {
    if (std::isfinite(fovy) && fovy > static_cast<RealType>(0.0) &&
        fovy < static_cast<RealType>(180.0)) {
        fovy_ = fovy;
    }
}

void Camera3D::SetAspect(const RealType& aspect) {
    if (std::isfinite(aspect) && aspect > static_cast<RealType>(0.0)) {
        aspect_ = aspect;
    }
}

void Camera3D::SetNear(const RealType& near) {
    if (std::isfinite(near) && near >= static_cast<RealType>(1.0e-4)) {
        near_ = near;
    }
}

void Camera3D::SetFar(const RealType& far) {
    if (std::isfinite(far) && far >= static_cast<RealType>(1.0e-3)) {
        far_ = far;
    }
}

void Camera3D::SetProjectionType(ProjectionType mode) {
    mode_ = mode;
}

void Camera3D::SetOrthoSize(const RealType& ortho_size) {
    if (std::isfinite(ortho_size) && ortho_size > static_cast<RealType>(0.0)) {
        ortho_size_ = ortho_size;
    }
}

void Camera3D::SetImageWidth(int width) {
    if (width >= 1) {
        image_width_ = width;
    }
}

void Camera3D::SetImageHeight(int height) {
    if (height >= 1) {
        image_height_ = height;
    }
}

void Camera3D::SetResolution(int width, int height) {
    SetImageWidth(width);
    SetImageHeight(height);
}

void Camera3D::SetOpticalFrame(CameraOpticalFrame optical_frame) {
    optical_frame_ = optical_frame;
}

void Camera3D::SetIntrinsicsMode(CameraIntrinsicsMode mode) {
    intrinsics_mode_ = mode;
}

void Camera3D::SetFx(const RealType& fx) {
    if (std::isfinite(fx) && fx >= static_cast<RealType>(0.0)) {
        fx_ = fx;
    }
}

void Camera3D::SetFy(const RealType& fy) {
    if (std::isfinite(fy) && fy >= static_cast<RealType>(0.0)) {
        fy_ = fy;
    }
}

void Camera3D::SetCx(const RealType& cx) {
    if (std::isfinite(cx)) {
        cx_ = cx;
    }
}

void Camera3D::SetCy(const RealType& cy) {
    if (std::isfinite(cy)) {
        cy_ = cy;
    }
}

void Camera3D::SetPinholeIntrinsics(int width,
                                    int height,
                                    RealType fx,
                                    RealType fy,
                                    RealType cx,
                                    RealType cy) {
    if (width < 1 || height < 1 ||
        !std::isfinite(fx) || fx <= static_cast<RealType>(0.0) ||
        !std::isfinite(fy) || fy <= static_cast<RealType>(0.0) ||
        !std::isfinite(cx) || !std::isfinite(cy)) {
        return;
    }
    image_width_ = width;
    image_height_ = height;
    fx_ = fx;
    fy_ = fy;
    cx_ = cx;
    cy_ = cy;
    intrinsics_mode_ = CameraIntrinsicsMode::Pinhole;
    const CameraIntrinsics computed = CameraIntrinsics::FromPinhole(
            width,
            height,
            static_cast<double>(fx),
            static_cast<double>(fy),
            static_cast<double>(cx),
            static_cast<double>(cy),
            static_cast<double>(near_),
            static_cast<double>(far_),
            optical_frame_);
    fovy_ = static_cast<RealType>(std::clamp(computed.fov_y_deg, 1.0, 179.0));
}

void Camera3D::SetStereoBaseline(const RealType& baseline_m) {
    if (std::isfinite(baseline_m) && baseline_m >= static_cast<RealType>(0.0)) {
        stereo_baseline_ = baseline_m;
    }
}

void Camera3D::SetFrameId(const std::string& frame_id) {
    frame_id_ = frame_id;
}

void Camera3D::SetPerspective(RealType fovy_degrees, RealType z_near, RealType z_far) {
    mode_ = Perspective;
    SetFovy(fovy_degrees);
    SetNear(z_near);
    SetFar(z_far);
}

void Camera3D::TryApplyLookAtToNodeTransform() {
    if (!IsFiniteVec3(eye_) || !IsFiniteVec3(at_) || !IsFiniteVec3(up_)) {
        return;
    }

    const Vector3d eye_d = eye_.cast<double>();
    const Vector3d at_d = at_.cast<double>();
    const Vector3d up_d = up_.cast<double>();

    Vector3d dir = eye_d - at_d;
    const double dir_norm = dir.norm();
    if (dir_norm <= 1.0e-9) {
        return;
    }
    dir /= dir_norm;

    Vector3d right = up_d.cross(dir);
    const double right_norm = right.norm();
    if (right_norm <= 1.0e-9) {
        return;
    }
    right /= right_norm;

    Vector3d new_up = dir.cross(right);
    new_up.normalize();

    Matrix4d world_from_gl = Matrix4d::Identity();
    world_from_gl.block<3, 1>(0, 0) = right;
    world_from_gl.block<3, 1>(0, 1) = new_up;
    world_from_gl.block<3, 1>(0, 2) = dir;
    world_from_gl.block<3, 1>(0, 3) = eye_d;

    Matrix4d gl_to_optical = Matrix4d::Identity();
    gl_to_optical.block<3, 3>(0, 0) = CameraOpticalRotationFromGL(optical_frame_);
    const Matrix4d world_from_optical = world_from_gl * gl_to_optical;

    Affine3 target_world = Affine3::Identity();
    target_world.matrix() = world_from_optical.cast<RealType>();

    if (IsInsideTree()) {
        SetGlobalTransform(target_world);
    } else if (const Node3D* parent = GetParentNode3D()) {
        const Affine3 parent_world = ResolveDetachedNodeWorldTransform(parent);
        SetTransform(parent_world.inverse() * target_world);
    } else {
        SetTransform(target_world);
    }
}

void Camera3D::SetViewMatrix(const Vector3& eye, const Vector3& at, const Vector3& up) {
    eye_ = eye;
    at_ = at;
    up_ = up;
    TryApplyLookAtToNodeTransform();
}

void Camera3D::SetViewMatrixEye(const Vector3& eye) {
    eye_ = eye;
    TryApplyLookAtToNodeTransform();
}

void Camera3D::SetViewMatrixAt(const Vector3& at) {
    at_ = at;
    TryApplyLookAtToNodeTransform();
}

void Camera3D::SetViewMatrixUp(const Vector3& up) {
    up_ = up;
    TryApplyLookAtToNodeTransform();
}

Affine3 Camera3D::ResolveWorldTransform() const {
    return ResolveDetachedNodeWorldTransform(this);
}

Matrix4d Camera3D::GetOpticalToWorldTransform() const {
    const Affine3 world = ResolveWorldTransform();
    return OrthonormalizeRigidTransform(world.matrix().cast<double>());
}

Matrix4d Camera3D::GetCameraToWorldTransform() const {
    return ComputeExtrinsics().world_from_camera_gl;
}

Vector3 Camera3D::GetCameraWorldPosition() const {
    return ComputeExtrinsics().world_position.cast<RealType>();
}

CameraIntrinsics Camera3D::ComputeIntrinsics(int target_width, int target_height) const {
    const int base_w = std::max(image_width_, 1);
    const int base_h = std::max(image_height_, 1);
    const int out_w = target_width > 0 ? target_width : base_w;
    const int out_h = target_height > 0 ? target_height : base_h;
    const double safe_near = std::isfinite(near_) && near_ > static_cast<RealType>(0.0)
                                     ? static_cast<double>(near_)
                                     : 0.05;
    const double safe_far = std::isfinite(far_) && static_cast<double>(far_) > safe_near
                                    ? static_cast<double>(far_)
                                    : safe_near + 1.0;

    if (intrinsics_mode_ == CameraIntrinsicsMode::Pinhole &&
        std::isfinite(fx_) && fx_ > static_cast<RealType>(0.0) &&
        std::isfinite(fy_) && fy_ > static_cast<RealType>(0.0) &&
        std::isfinite(cx_) && std::isfinite(cy_)) {
        return CameraIntrinsics::FromPinhole(base_w,
                                             base_h,
                                             static_cast<double>(fx_),
                                             static_cast<double>(fy_),
                                             static_cast<double>(cx_),
                                             static_cast<double>(cy_),
                                             safe_near,
                                             safe_far,
                                             optical_frame_)
                .ScaledTo(out_w, out_h);
    }

    return CameraIntrinsics::FromFovY(out_w,
                                      out_h,
                                      static_cast<double>(fovy_),
                                      safe_near,
                                      safe_far,
                                      optical_frame_);
}

CameraExtrinsics Camera3D::ComputeExtrinsics() const {
    const Affine3 world = ResolveWorldTransform();
    return CameraExtrinsics::FromWorldOpticalTransform(
            world.matrix().cast<double>(), optical_frame_);
}

CameraExtrinsics Camera3D::ComputeStereoEyeExtrinsics(StereoEye eye,
                                                      double baseline_override_m) const {
    const double baseline = baseline_override_m >= 0.0
                                    ? baseline_override_m
                                    : static_cast<double>(stereo_baseline_);
    const double signed_half = (eye == StereoEye::Left ? -0.5 : 0.5) * baseline;
    Matrix4d eye_offset = Matrix4d::Identity();
    eye_offset(0, 3) = signed_half;
    const Matrix4d world_from_eye_optical = GetOpticalToWorldTransform() * eye_offset;
    return CameraExtrinsics::FromWorldOpticalTransform(world_from_eye_optical, optical_frame_);
}

Matrix4 Camera3D::GetViewMatrix() const {
    return ComputeExtrinsics().view_gl.cast<RealType>();
}

Matrix4 Camera3D::GetProjectionMatrix() const {
    const RealType safe_near = std::isfinite(near_) && near_ > static_cast<RealType>(1.0e-6)
                                       ? near_
                                       : static_cast<RealType>(0.05);
    const RealType safe_far = std::isfinite(far_) && far_ > safe_near + static_cast<RealType>(1.0e-4)
                                      ? far_
                                      : safe_near + static_cast<RealType>(1.0);
    const RealType safe_aspect = std::isfinite(aspect_) && aspect_ > static_cast<RealType>(1.0e-6)
                                         ? aspect_
                                         : static_cast<RealType>(1.0);
    if (mode_ == Orthogonal) {
        const RealType half_h = static_cast<RealType>(0.5) *
                                std::max(ortho_size_, static_cast<RealType>(1.0e-4));
        const RealType half_w = half_h * safe_aspect;
        return Matrix4::Ortho(-half_w, half_w, -half_h, half_h, safe_near, safe_far);
    }
    if (intrinsics_mode_ == CameraIntrinsicsMode::Pinhole &&
        fx_ > static_cast<RealType>(0.0) && fy_ > static_cast<RealType>(0.0)) {
        return ComputeIntrinsics(image_width_, image_height_).PerspectiveProjectionMatrix();
    }
    return Matrix4::Perspective(fovy_, safe_aspect, safe_near, safe_far);
}

Matrix4 Camera3D::GetProjectionMatrixForResolution(int width, int height) const {
    const int safe_w = std::max(width, 1);
    const int safe_h = std::max(height, 1);
    const RealType safe_near = std::isfinite(near_) && near_ > static_cast<RealType>(1.0e-6)
                                       ? near_
                                       : static_cast<RealType>(0.05);
    const RealType safe_far = std::isfinite(far_) && far_ > safe_near + static_cast<RealType>(1.0e-4)
                                      ? far_
                                      : safe_near + static_cast<RealType>(1.0);
    if (mode_ == Orthogonal) {
        const RealType aspect = static_cast<RealType>(safe_w) / static_cast<RealType>(safe_h);
        const RealType half_h = static_cast<RealType>(0.5) *
                                std::max(ortho_size_, static_cast<RealType>(1.0e-4));
        const RealType half_w = half_h * aspect;
        return Matrix4::Ortho(-half_w, half_w, -half_h, half_h, safe_near, safe_far);
    }
    return ComputeIntrinsics(safe_w, safe_h).PerspectiveProjectionMatrix();
}

bool Camera3D::ValidatePropertyValue(const std::string& property_name,
                                     const Variant& value,
                                     Variant* out_accepted_value) const {
    if (!value.is_valid()) {
        return false;
    }

    if (property_name == "fov_y") {
        bool ok = false;
        const RealType v = value.convert<RealType>(&ok);
        if (!ok || !std::isfinite(v) || v < static_cast<RealType>(1.0) ||
            v > static_cast<RealType>(179.0)) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(v);
        }
        return true;
    }

    if (property_name == "z_near") {
        bool ok = false;
        const RealType v = value.convert<RealType>(&ok);
        if (!ok || !std::isfinite(v) || v < static_cast<RealType>(1.0e-4)) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(v);
        }
        return true;
    }

    if (property_name == "z_far") {
        bool ok = false;
        const RealType v = value.convert<RealType>(&ok);
        if (!ok || !std::isfinite(v) || v < static_cast<RealType>(1.0e-3)) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(v);
        }
        return true;
    }

    if (property_name == "ortho_size") {
        bool ok = false;
        const RealType v = value.convert<RealType>(&ok);
        if (!ok || !std::isfinite(v) || v < static_cast<RealType>(1.0e-4)) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(v);
        }
        return true;
    }

    if (property_name == "image_width" || property_name == "image_height") {
        bool ok = false;
        const int v = value.convert<int>(&ok);
        if (!ok || v < 1 || v > 16384) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(v);
        }
        return true;
    }

    if (property_name == "fx" || property_name == "fy" || property_name == "stereo_baseline") {
        bool ok = false;
        const RealType v = value.convert<RealType>(&ok);
        if (!ok || !std::isfinite(v) || v < static_cast<RealType>(0.0)) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(v);
        }
        return true;
    }

    if (property_name == "cx" || property_name == "cy") {
        bool ok = false;
        const RealType v = value.convert<RealType>(&ok);
        if (!ok || !std::isfinite(v)) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(v);
        }
        return true;
    }

    return Node3D::ValidatePropertyValue(property_name, value, out_accepted_value);
}

} // namespace gobot

GOBOT_REGISTRATION {
    rttr::registration::enumeration<gobot::Camera3D::ProjectionType>("CameraProjectionType")(
            rttr::value("Perspective", gobot::Camera3D::ProjectionType::Perspective),
            rttr::value("Orthogonal", gobot::Camera3D::ProjectionType::Orthogonal));

    rttr::registration::enumeration<gobot::CameraOpticalFrame>("CameraOpticalFrame")(
            rttr::value("OpenGL", gobot::CameraOpticalFrame::OpenGL),
            rttr::value("OpenCV", gobot::CameraOpticalFrame::OpenCV));

    rttr::registration::enumeration<gobot::CameraIntrinsicsMode>("CameraIntrinsicsMode")(
            rttr::value("FieldOfView", gobot::CameraIntrinsicsMode::FieldOfView),
            rttr::value("Pinhole", gobot::CameraIntrinsicsMode::Pinhole));

    Class_<gobot::Camera3D>("Camera3D")
            .constructor()(gobot::CtorAsRawPtr)
            .property("projection_type",
                      &gobot::Camera3D::GetProjectionType,
                      &gobot::Camera3D::SetProjectionType)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Lens")))
            .property("fov_y", &gobot::Camera3D::GetFovy, &gobot::Camera3D::SetFovy)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Lens")
                                .SetUnit("deg")
                                .SetRange(1.0, 179.0, 0.5, true, true)))
            .property("ortho_size", &gobot::Camera3D::GetOrthoSize, &gobot::Camera3D::SetOrthoSize)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Lens")
                                .SetUnit("m")
                                .SetRange(1.0e-4, std::nullopt, 0.05, false, true)))
            .property("z_near", &gobot::Camera3D::GetNear, &gobot::Camera3D::SetNear)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Lens")
                                .SetUnit("m")
                                .SetRange(1.0e-4, std::nullopt, 0.0, false, true)))
            .property("z_far", &gobot::Camera3D::GetFar, &gobot::Camera3D::SetFar)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Lens")
                                .SetUnit("m")
                                .SetRange(1.0e-3, std::nullopt, 0.0, false, true)))
            .property("image_width",
                      &gobot::Camera3D::GetImageWidth,
                      &gobot::Camera3D::SetImageWidth)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Calibration")
                                .SetUnit("px")
                                .SetRange(1.0, 16384.0, 1.0, true, true)))
            .property("image_height",
                      &gobot::Camera3D::GetImageHeight,
                      &gobot::Camera3D::SetImageHeight)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Calibration")
                                .SetUnit("px")
                                .SetRange(1.0, 16384.0, 1.0, true, true)))
            .property("optical_frame",
                      &gobot::Camera3D::GetOpticalFrame,
                      &gobot::Camera3D::SetOpticalFrame)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Calibration")))
            .property("intrinsics_mode",
                      &gobot::Camera3D::GetIntrinsicsMode,
                      &gobot::Camera3D::SetIntrinsicsMode)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Calibration")))
            .property("fx", &gobot::Camera3D::GetFx, &gobot::Camera3D::SetFx)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Calibration")
                                .SetUnit("px")
                                .SetRange(0.0, std::nullopt, 1.0, false, true)))
            .property("fy", &gobot::Camera3D::GetFy, &gobot::Camera3D::SetFy)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Calibration")
                                .SetUnit("px")
                                .SetRange(0.0, std::nullopt, 1.0, false, true)))
            .property("cx", &gobot::Camera3D::GetCx, &gobot::Camera3D::SetCx)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Calibration").SetUnit("px")))
            .property("cy", &gobot::Camera3D::GetCy, &gobot::Camera3D::SetCy)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Calibration").SetUnit("px")))
            .property("stereo_baseline",
                      &gobot::Camera3D::GetStereoBaseline,
                      &gobot::Camera3D::SetStereoBaseline)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetGroup("Stereo")
                                .SetUnit("m")
                                .SetRange(0.0, std::nullopt, 0.001, false, true)))
            .property("frame_id", &gobot::Camera3D::GetFrameId, &gobot::Camera3D::SetFrameId)(
                    AddMetaPropertyInfo(PropertyInfo().SetGroup("Identity")))
            // Legacy RTTR look-at setters kept non-persisted so Node3D transform remains authoritative in .jscn.
            .property("eye", &gobot::Camera3D::GetViewMatrixEye, &gobot::Camera3D::SetViewMatrixEye)(
                    AddMetaPropertyInfo(PropertyInfo().SetUsageFlags(PropertyUsageFlags::None)))
            .property("target", &gobot::Camera3D::GetViewMatrixAt, &gobot::Camera3D::SetViewMatrixAt)(
                    AddMetaPropertyInfo(PropertyInfo().SetUsageFlags(PropertyUsageFlags::None)))
            .property("up", &gobot::Camera3D::GetViewMatrixUp, &gobot::Camera3D::SetViewMatrixUp)(
                    AddMetaPropertyInfo(PropertyInfo().SetUsageFlags(PropertyUsageFlags::None)));
};
