/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/core/math/matrix.hpp"
#include "gobot_export.h"

#include <cstdint>
#include <string>

namespace gobot {

enum class CameraOpticalFrame : std::uint8_t {
    // +X right, +Y up, -Z forward (Gobot / OpenGL / MuJoCo native camera frame).
    OpenGL = 0,
    // +X right, +Y down, +Z forward (ROS / OpenCV standard optical frame).
    OpenCV = 1
};

enum class CameraIntrinsicsMode : std::uint8_t {
    // Symmetric pinhole derived from vertical field of view and resolution.
    FieldOfView = 0,
    // Calibrated pinhole specified directly by pixel intrinsics (fx, fy, cx, cy).
    Pinhole = 1
};

enum class StereoEye : std::uint8_t {
    Left = 0,
    Right = 1
};

GOBOT_EXPORT const char* ToString(CameraOpticalFrame frame);
GOBOT_EXPORT const char* ToString(CameraIntrinsicsMode mode);
GOBOT_EXPORT const char* ToString(StereoEye eye);

// Proper SO(3) rotation converting OpenGL camera coordinates to the given optical
// frame (and its inverse, since diag(1, -1, -1) is self-inverse).
GOBOT_EXPORT Matrix3d CameraOpticalRotationFromGL(CameraOpticalFrame frame);

// Orthonormalizes the 3x3 rotational basis of a homogeneous transform while
// preserving translation, returning a proper right-handed rigid SE(3) matrix.
GOBOT_EXPORT Matrix4d OrthonormalizeRigidTransform(const Matrix4d& transform);

// Exact rigid SE(3) inverse [R^T, -R^T * t; 0, 1] for an orthonormal transform.
GOBOT_EXPORT Matrix4d RigidTransformInverse(const Matrix4d& transform);

struct GOBOT_EXPORT CameraIntrinsics {
    int width = 640;
    int height = 480;
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    double z_near = 0.05;
    double z_far = 4000.0;
    double fov_y_deg = 75.0;
    CameraOpticalFrame optical_frame = CameraOpticalFrame::OpenGL;

    [[nodiscard]] bool IsValid() const;
    [[nodiscard]] Matrix3d KMatrix() const;
    [[nodiscard]] CameraIntrinsics ScaledTo(int target_width, int target_height) const;

    // General off-center pinhole OpenGL perspective projection matrix (right-handed,
    // NDC Z in [-1, 1], image pixel origin (0, 0) at top-left with +u right, +v down).
    [[nodiscard]] Matrix4 PerspectiveProjectionMatrix() const;

    static CameraIntrinsics FromFovY(int width,
                                     int height,
                                     double fov_y_deg,
                                     double z_near = 0.05,
                                     double z_far = 4000.0,
                                     CameraOpticalFrame optical_frame = CameraOpticalFrame::OpenGL);

    static CameraIntrinsics FromPinhole(int width,
                                        int height,
                                        double fx,
                                        double fy,
                                        double cx,
                                        double cy,
                                        double z_near = 0.05,
                                        double z_far = 4000.0,
                                        CameraOpticalFrame optical_frame = CameraOpticalFrame::OpenGL);
};

struct GOBOT_EXPORT CameraExtrinsics {
    // Rigid SE(3) pose of the OpenGL camera frame (+X right, +Y up, -Z forward) in world.
    Matrix4d world_from_camera_gl = Matrix4d::Identity();
    // Rigid SE(3) pose of the camera's declared optical frame in world.
    Matrix4d world_from_optical = Matrix4d::Identity();
    // Rigid SE(3) pose of the ROS/OpenCV optical frame (+X right, +Y down, +Z forward) in world.
    Matrix4d world_from_opencv = Matrix4d::Identity();
    // Rigid SE(3) OpenGL view matrix (camera_gl_from_world = inverse(world_from_camera_gl)).
    Matrix4d view_gl = Matrix4d::Identity();
    Vector3d world_position = Vector3d::Zero();
    CameraOpticalFrame optical_frame = CameraOpticalFrame::OpenGL;

    [[nodiscard]] bool IsValid() const;

    static CameraExtrinsics FromWorldOpticalTransform(const Matrix4d& world_from_optical,
                                                      CameraOpticalFrame optical_frame);
};

struct GOBOT_EXPORT CameraObservationMetadata {
    std::string camera_name;
    std::string camera_path;
    std::string frame_id;
    double simulation_time = 0.0;
    std::uint64_t simulation_tick = 0;
    std::uint64_t simulation_epoch = 0;
    std::uint64_t environment_epoch = 0;
    std::uint32_t environment_id = 0;
    bool has_simulation_state = false;
    CameraIntrinsics intrinsics;
    CameraExtrinsics extrinsics;
    double stereo_baseline_m = 0.0;
    std::string stereo_pair_id;
};

} // namespace gobot
