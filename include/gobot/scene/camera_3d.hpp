/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-2-28
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/core/camera_types.hpp"
#include "gobot/scene/node_3d.hpp"

#include <string>

namespace gobot {

class GOBOT_EXPORT Camera3D : public Node3D {
    GOBCLASS(Camera3D, Node3D)
public:
    enum ProjectionType : std::uint8_t {
        Perspective = 0,
        Orthogonal = 1
    };

    Camera3D();

    void SetFovy(const RealType& fovy);

    FORCE_INLINE RealType GetFovy() const { return fovy_; }

    void SetAspect(const RealType& aspect);

    FORCE_INLINE RealType GetAspect() const { return aspect_; }

    void SetNear(const RealType& near);

    FORCE_INLINE RealType GetNear() const { return near_; }

    void SetFar(const RealType& far);

    FORCE_INLINE RealType GetFar() const { return far_; }

    void SetProjectionType(ProjectionType mode);

    FORCE_INLINE ProjectionType GetProjectionType() const { return mode_; }

    void SetOrthoSize(const RealType& ortho_size);

    FORCE_INLINE RealType GetOrthoSize() const { return ortho_size_; }

    void SetImageWidth(int width);

    FORCE_INLINE int GetImageWidth() const { return image_width_; }

    void SetImageHeight(int height);

    FORCE_INLINE int GetImageHeight() const { return image_height_; }

    void SetResolution(int width, int height);

    void SetOpticalFrame(CameraOpticalFrame optical_frame);

    FORCE_INLINE CameraOpticalFrame GetOpticalFrame() const { return optical_frame_; }

    void SetIntrinsicsMode(CameraIntrinsicsMode mode);

    FORCE_INLINE CameraIntrinsicsMode GetIntrinsicsMode() const { return intrinsics_mode_; }

    void SetFx(const RealType& fx);
    FORCE_INLINE RealType GetFx() const { return fx_; }

    void SetFy(const RealType& fy);
    FORCE_INLINE RealType GetFy() const { return fy_; }

    void SetCx(const RealType& cx);
    FORCE_INLINE RealType GetCx() const { return cx_; }

    void SetCy(const RealType& cy);
    FORCE_INLINE RealType GetCy() const { return cy_; }

    void SetPinholeIntrinsics(int width,
                              int height,
                              RealType fx,
                              RealType fy,
                              RealType cx,
                              RealType cy);

    void SetStereoBaseline(const RealType& baseline_m);
    FORCE_INLINE RealType GetStereoBaseline() const { return stereo_baseline_; }
    FORCE_INLINE bool IsStereo() const { return stereo_baseline_ > static_cast<RealType>(0.0); }

    void SetFrameId(const std::string& frame_id);
    FORCE_INLINE const std::string& GetFrameId() const { return frame_id_; }

    void SetPerspective(RealType fovy_degrees, RealType z_near, RealType z_far);

    void SetViewMatrix(const Vector3& eye, const Vector3& at, const Vector3& up);

    void SetViewMatrixEye(const Vector3& eye);

    void SetViewMatrixAt(const Vector3& at);

    void SetViewMatrixUp(const Vector3& up);

    FORCE_INLINE Vector3 GetViewMatrixEye() const { return eye_; };

    FORCE_INLINE Vector3 GetViewMatrixAt() const { return at_; };

    FORCE_INLINE Vector3 GetViewMatrixUp() const { return up_; };

    // Resolves this node's world transform whether inside a SceneTree or in a detached subtree.
    [[nodiscard]] Affine3 ResolveWorldTransform() const;

    // Rigid SE(3) pose of the camera's declared optical frame in world coordinates.
    [[nodiscard]] Matrix4d GetOpticalToWorldTransform() const;

    // Rigid SE(3) pose of the OpenGL camera frame (+X right, +Y up, -Z forward) in world.
    [[nodiscard]] Matrix4d GetCameraToWorldTransform() const;

    // World-space optical center position derived from the Node3D hierarchy.
    [[nodiscard]] Vector3 GetCameraWorldPosition() const;

    // Standardized exact-double calibration queries.
    [[nodiscard]] CameraIntrinsics ComputeIntrinsics(int target_width = 0,
                                                     int target_height = 0) const;
    [[nodiscard]] CameraExtrinsics ComputeExtrinsics() const;
    [[nodiscard]] CameraExtrinsics ComputeStereoEyeExtrinsics(
            StereoEye eye,
            double baseline_override_m = -1.0) const;

    Matrix4 GetViewMatrix() const;

    Matrix4 GetProjectionMatrix() const;

    [[nodiscard]] Matrix4 GetProjectionMatrixForResolution(int width, int height) const;

    bool ValidatePropertyValue(const std::string& property_name,
                               const Variant& value,
                               Variant* out_accepted_value) const override;

private:
    void TryApplyLookAtToNodeTransform();

    RealType fovy_ = 75.0;
    RealType aspect_ = 1.0;
    RealType near_ = 0.05;
    RealType far_ = 4000.0;
    RealType ortho_size_ = 2.0;

    ProjectionType mode_ = Perspective;

    int image_width_ = 640;
    int image_height_ = 480;
    CameraOpticalFrame optical_frame_ = CameraOpticalFrame::OpenGL;
    CameraIntrinsicsMode intrinsics_mode_ = CameraIntrinsicsMode::FieldOfView;
    RealType fx_ = 0.0;
    RealType fy_ = 0.0;
    RealType cx_ = 0.0;
    RealType cy_ = 0.0;
    RealType stereo_baseline_ = 0.0;
    std::string frame_id_;

    // Legacy look-at cache used by editor orbit helpers and SetViewMatrix* convenience setters.
    Vector3 eye_{0.0, -1.0, 0.0};
    Vector3 at_{0.0, 0.0, 0.0};
    Vector3 up_{0.0, 0.0, 1.0};
};


}
