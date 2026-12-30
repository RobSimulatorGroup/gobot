/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Zikun Yu, 23-2-13
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/node_3d.hpp"
#include "gobot/core/registration.hpp"

#include <algorithm>
#include <cmath>
#include <type_traits>

namespace gobot {

namespace {

bool IsLinearOrthogonal(const Matrix3 &linear) {
    constexpr RealType kEps = std::is_same_v<RealType, double>
            ? static_cast<RealType>(1e-12)
            : static_cast<RealType>(1e-5);
    const RealType n0 = linear.col(0).norm();
    const RealType n1 = linear.col(1).norm();
    const RealType n2 = linear.col(2).norm();
    if (n0 > kEps && n1 > kEps &&
        std::abs(linear.col(0).dot(linear.col(1))) > kEps * n0 * n1) {
        return false;
    }
    if (n0 > kEps && n2 > kEps &&
        std::abs(linear.col(0).dot(linear.col(2))) > kEps * n0 * n2) {
        return false;
    }
    if (n1 > kEps && n2 > kEps &&
        std::abs(linear.col(1).dot(linear.col(2))) > kEps * n1 * n2) {
        return false;
    }
    return true;
}

void OrthogonalizeLinearPreservingReflection(Matrix3 &linear) {
    constexpr RealType kNormEps = std::is_same_v<RealType, double>
            ? static_cast<RealType>(1e-12)
            : static_cast<RealType>(1e-6);

    const RealType col_norms[3] = {
            linear.col(0).norm(),
            linear.col(1).norm(),
            linear.col(2).norm()
    };

    // Modified Gram-Schmidt preserves each non-singular column's half-space direction
    // (so det(basis) keeps the sign of det(linear)), avoiding the sign inversion that
    // happens when Gram-Schmidt is combined with signed GetScale().
    Vector3 basis[3] = {Vector3::Zero(), Vector3::Zero(), Vector3::Zero()};
    bool valid[3] = {false, false, false};

    for (int i = 0; i < 3; ++i) {
        if (col_norms[i] <= kNormEps) {
            continue;
        }
        Vector3 v = linear.col(i);
        for (int j = 0; j < i; ++j) {
            if (valid[j]) {
                v -= basis[j] * basis[j].dot(v);
            }
        }
        const RealType v_norm = v.norm();
        if (v_norm > kNormEps * col_norms[i]) {
            basis[i] = v / v_norm;
            valid[i] = true;
        }
    }

    const auto pick_orthogonal_unit = [](const Vector3 &u) -> Vector3 {
        const Vector3 ref = std::abs(u.x()) < static_cast<RealType>(0.9)
                ? Vector3::UnitX()
                : Vector3::UnitY();
        return (ref - u * u.dot(ref)).normalized();
    };

    for (int i = 0; i < 3; ++i) {
        if (valid[i] || col_norms[i] <= kNormEps) {
            continue;
        }
        int valid_indices[3] = {0, 0, 0};
        int valid_count = 0;
        for (int k = 0; k < 3; ++k) {
            if (valid[k]) {
                valid_indices[valid_count++] = k;
            }
        }
        if (valid_count == 2) {
            const Vector3 w = basis[valid_indices[0]].cross(basis[valid_indices[1]]);
            const RealType w_norm = w.norm();
            basis[i] = w_norm > kNormEps
                    ? (w / w_norm)
                    : pick_orthogonal_unit(basis[valid_indices[0]]);
        } else if (valid_count == 1) {
            basis[i] = pick_orthogonal_unit(basis[valid_indices[0]]);
        } else {
            basis[i] = Vector3::Unit(i);
        }
        valid[i] = true;
    }

    for (int i = 0; i < 3; ++i) {
        if (col_norms[i] <= kNormEps) {
            linear.col(i).setZero();
        } else {
            linear.col(i) = basis[i] * col_norms[i];
        }
    }
}

} // namespace

void Node3D::NotifyDirty() {
    // todo: add to transform change list
}

void Node3D::UpdateLocalTransform() const {
    // This function is called when the local transform (data.local_transform) is dirty
    // and the right value is contained in the Euler rotation and scale.

    local_transform_.SetEulerAngleScaled(euler_, scale_, euler_order_);

    dirty_ &= ~DIRTY_LOCAL_TRANSFORM;
}

void Node3D::UpdateEulerAndScale() const {
    // This function is called when the Euler rotation (euler_rotation_) is dirty
    // and the right value is contained in the local transform.

    scale_ = local_transform_.GetScale();
    euler_ = local_transform_.GetEulerAngle(euler_order_);
    euler_degrees_cache_.reset();

    dirty_ &= ~DIRTY_EULER_AND_SCALE;
}

void Node3D::PropagateTransformChanged(Node3D *node) {
    if (!IsInsideTree()) return;

    for (Node3D *c : children_) {
        c->PropagateTransformChanged(node);
    }

    // todo: add to transform change list
    dirty_ |= DIRTY_GLOBAL_TRANSFORM;
}

void Node3D::AddChildNotify(Node *child) {
    auto* child_3d = Object::PointerCastTo<Node3D>(child);
    if (child_3d == nullptr) {
        return;
    }

    if (std::find(children_.begin(), children_.end(), child_3d) == children_.end()) {
        children_.push_back(child_3d);
    }
    child_3d->parent_ = this;
    child_3d->PropagateTransformChanged(child_3d);
}

void Node3D::RemoveChildNotify(Node *child) {
    auto* child_3d = Object::PointerCastTo<Node3D>(child);
    if (child_3d == nullptr) {
        return;
    }

    children_.erase(std::remove(children_.begin(), children_.end(), child_3d), children_.end());
    child_3d->parent_ = nullptr;
    child_3d->PropagateTransformChanged(child_3d);
}

void Node3D::NotificationCallBack(NotificationType notification) {
    switch (notification) {
        case NotificationType::EnterTree: {
            ERR_FAIL_COND(!GetTree());

            Node *p = GetParent();
            if (p) {
                // dynamic_cast may fail such that parent_ remains nullptr
                parent_ = dynamic_cast<Node3D *>(p);
            }

            dirty_ |= DIRTY_GLOBAL_TRANSFORM; // Global is always dirty upon entering a scene
            NotifyDirty();

            Notification(NotificationType::EnterWorld);
            // todo: update visibility
        } break;

        case NotificationType::ExitTree: {
            Notification(NotificationType::ExitWorld, true);
            // todo: remove from transform change list
            parent_ = nullptr;
            // todo: update visibility
        } break;

        case NotificationType::EnterWorld: {
            // todo: reset inside_world_ to update gizmo
            // todo: iteratively get parent as viewport
        } break;

        case NotificationType::ExitWorld: {
            // todo: clear gizmo
            // todo: reset viewport
            // todo: reset inside_world_
        } break;

        case NotificationType::TransformChanged: {
            // todo: update gizmo transform
        } break;
    }
}

Node3D *Node3D::GetParentNode3D() const {
    return dynamic_cast<Node3D *>(GetParent());
}

void Node3D::SetPosition(const Vector3 &position) {
    local_transform_.translation() = position;
    PropagateTransformChanged(this);

    if (notify_local_transform_) {
        Notification(NotificationType::LocalTransformChanged);
    }
}

Vector3 Node3D::GetPosition() const {
    return local_transform_.translation();
}

void Node3D::SetRotationEditMode(RotationEditMode mode) {
    if (rotation_edit_mode_ == mode) {
        return;
    }

    bool transform_changed = false;
    if (rotation_edit_mode_ == RotationEditMode::RotationMatrix &&
        !(dirty_ & DIRTY_LOCAL_TRANSFORM) &&
        local_transform_has_raw_matrix_) {
        Matrix3 linear = local_transform_.linear();
        if (!IsLinearOrthogonal(linear)) {
            OrthogonalizeLinearPreservingReflection(linear);
            local_transform_.linear() = linear;
            euler_degrees_cache_.reset();
            dirty_ |= DIRTY_EULER_AND_SCALE;
            transform_changed = true;
        }
        local_transform_has_raw_matrix_ = false;
    }

    rotation_edit_mode_ = mode;

    if (mode == RotationEditMode::Euler && (dirty_ & DIRTY_EULER_AND_SCALE)) {
        // If going to Euler mode, ensure that vectors are _not_ dirty, else the retrieved value may be wrong.
        // Otherwise, keep what is there, so switching back and forth between modes does not break the vectors.

        UpdateEulerAndScale();
    }

    if (transform_changed) {
        PropagateTransformChanged(this);
        if (notify_local_transform_) {
            Notification(NotificationType::LocalTransformChanged);
        }
    }

    // todo: notify property list changed
}

Node3D::RotationEditMode Node3D::GetRotationEditMode() const {
    return rotation_edit_mode_;
}

void Node3D::SetEulerOrder(EulerOrder order) {
    if (euler_order_ == order) {
        return;
    }

    if (dirty_ & DIRTY_EULER_AND_SCALE) {
        euler_order_ = order;
        UpdateEulerAndScale();
    } else {
        // Re-express the cached pure rotation in the new Euler order without changing
        // local_transform_ or signed scale_. If DIRTY_LOCAL_TRANSFORM is set, keep it set
        // so local_transform_ will still be rebuilt from the converted Euler angles and scale_.
        Affine3 rotation_transform = Affine3::Identity();
        rotation_transform.SetEulerAngle(euler_, euler_order_);
        euler_order_ = order;
        euler_ = rotation_transform.GetEulerAngle(euler_order_);
        euler_degrees_cache_.reset();
    }

    // todo: notify property list changed
}

EulerOrder Node3D::GetEulerOrder() const {
    return euler_order_;
}

void Node3D::SetEulerInternal(const EulerAngle &euler_rad,
                              const std::optional<EulerAngle> &authored_euler_deg) {
    if (dirty_ & DIRTY_EULER_AND_SCALE) {
        // Update scale only if rotation and scale are dirty, as rotation will be overridden.
        scale_ = local_transform_.GetScale();
        dirty_ &= ~DIRTY_EULER_AND_SCALE;
    }

    euler_ = euler_rad;
    euler_degrees_cache_ = authored_euler_deg;
    local_transform_has_raw_matrix_ = false;
    dirty_ = DIRTY_LOCAL_TRANSFORM;
    PropagateTransformChanged(this);
    if (notify_local_transform_) {
        Notification(NotificationType::LocalTransformChanged);
    }
}

void Node3D::SetEuler(const EulerAngle &euler_rad) {
    SetEulerInternal(euler_rad, std::nullopt);
}

EulerAngle Node3D::GetEuler() const {
    if (dirty_ & DIRTY_EULER_AND_SCALE) {
        UpdateEulerAndScale();
    }

    return euler_;
}

void Node3D::SetEulerDegree(const EulerAngle &euler_deg) {
    EulerAngle radians{DEG_TO_RAD(euler_deg[0]), DEG_TO_RAD(euler_deg[1]), DEG_TO_RAD(euler_deg[2])};
    SetEulerInternal(radians, euler_deg);
}

EulerAngle Node3D::GetEulerDegree() const {
    if (dirty_ & DIRTY_EULER_AND_SCALE) {
        UpdateEulerAndScale();
    }
    if (euler_degrees_cache_.has_value()) {
        return *euler_degrees_cache_;
    }

    return {RAD_TO_DEG(euler_[0]), RAD_TO_DEG(euler_[1]), RAD_TO_DEG(euler_[2])};
}

void Node3D::SetScale(const Vector3 &scale) {
    if (dirty_ & DIRTY_EULER_AND_SCALE) {
        // Update rotation only if rotation and scale are dirty, as scale will be overridden.
        euler_ = local_transform_.GetEulerAngle(euler_order_);
        euler_degrees_cache_.reset();
        dirty_ &= ~DIRTY_EULER_AND_SCALE;
    }

    scale_ = scale;
    local_transform_has_raw_matrix_ = false;
    dirty_ = DIRTY_LOCAL_TRANSFORM;
    PropagateTransformChanged(this);
    if (notify_local_transform_) {
        Notification(NotificationType::LocalTransformChanged);
    }
}

Vector3 Node3D::GetScale() const {
    if (dirty_ & DIRTY_EULER_AND_SCALE) {
        UpdateEulerAndScale();
    }

    return scale_;
}

void Node3D::SetQuaternion(const Quaternion &quaternion) {
    if (dirty_ & DIRTY_EULER_AND_SCALE) {
        // We need the scale part, so update it if dirty
        scale_ = local_transform_.GetScale();
        dirty_ &= ~DIRTY_EULER_AND_SCALE;
    }

    Affine3 rotation_transform = Affine3::Identity();
    rotation_transform.SetQuaternion(quaternion);
    local_transform_.linear() = rotation_transform.linear() * Eigen::Scaling(scale_.x(), scale_.y(), scale_.z());
    // Rotate/scale should not be marked dirty because that would cause precision loss issues with the scale.
    // Instead, extract Euler angles directly from the pure rotation so they stay paired with signed scale_.
    euler_ = rotation_transform.GetEulerAngle(euler_order_);
    euler_degrees_cache_.reset();
    local_transform_has_raw_matrix_ = false;

    dirty_ = DIRTY_NONE;

    PropagateTransformChanged(this);
    if (notify_local_transform_) {
        Notification(NotificationType::LocalTransformChanged);
    }
}

Quaternion Node3D::GetQuaternion() const {
    if (dirty_ & DIRTY_EULER_AND_SCALE) {
        UpdateEulerAndScale();
    }

    Affine3 rotation_transform = Affine3::Identity();
    rotation_transform.SetEulerAngle(euler_, euler_order_);
    return rotation_transform.GetQuaternion();
}

void Node3D::SetTransform(const Affine3 &transform) {
    local_transform_ = transform;
    euler_degrees_cache_.reset();
    local_transform_has_raw_matrix_ = true;
    dirty_ = DIRTY_EULER_AND_SCALE;

    PropagateTransformChanged(this);
    if (notify_local_transform_) {
        Notification(NotificationType::LocalTransformChanged);
    }
}

Affine3 Node3D::GetTransform() const {
    if (dirty_ & DIRTY_LOCAL_TRANSFORM) {
        UpdateLocalTransform();
    }

    return local_transform_;
}

void Node3D::SetGlobalTransform(const Affine3 &transform) {
    Affine3 local = parent_
                    ? parent_->GetGlobalTransform().inverse() * transform
                    : transform;

    SetTransform(local);
}

Affine3 Node3D::GetGlobalTransform() const {
    ERR_FAIL_COND_V(!IsInsideTree(), Affine3::Identity());

    if (dirty_ & DIRTY_GLOBAL_TRANSFORM) {
        if (dirty_ & DIRTY_LOCAL_TRANSFORM) {
            UpdateLocalTransform();
        }

        if (parent_) {
            global_transform_ = parent_->GetGlobalTransform() * local_transform_;
        } else {
            global_transform_ = local_transform_;
        }

        if (disable_scale_) {
            global_transform_.Orthonormalize();
        }

        dirty_ &= ~DIRTY_GLOBAL_TRANSFORM;
    }

    return global_transform_;
}

void Node3D::SetGlobalPosition(const Vector3 &position) {
    ERR_FAIL_COND(!IsInsideTree());
    const Vector3 local_position = parent_
            ? parent_->GetGlobalTransform().inverse() * position
            : position;
    SetPosition(local_position);
}

Vector3 Node3D::GetGlobalPosition() const {
    return GetGlobalTransform().translation();
}

void Node3D::SetGlobalRotation(const EulerAngle &euler_rad, EulerOrder order) {
    Affine3 transform = GetGlobalTransform();
    transform.SetEulerAngle(euler_rad, order);
    SetGlobalTransform(transform);
}

EulerAngle Node3D::GetGlobalRotation(EulerOrder order) const {
    return GetGlobalTransform().GetEulerAngle(order);
}

void Node3D::SetGlobalRotationDegree(const Vector3 &euler_deg, EulerOrder order) {
    Vector3 radians{DEG_TO_RAD(euler_deg.x()), DEG_TO_RAD(euler_deg.y()), DEG_TO_RAD((euler_deg.z()))};
    SetGlobalRotation(radians, order);
}

Vector3 Node3D::GetGlobalRotationDegree(EulerOrder order) const {
    Vector3 radians = GetGlobalRotation(order);
    return {RAD_TO_DEG(radians.x()), RAD_TO_DEG(radians.y()), RAD_TO_DEG(radians.z())};
}

Matrix3 Node3D::GetRotationMatrix() const {
    return GetTransform().linear();
}

Affine3 Node3D::GetRelativeTransform(const Node *parent) const {
    if (parent == this) {
        return Affine3::Identity();
    }

    ERR_FAIL_COND_V(!parent, Affine3::Identity());
    ERR_FAIL_COND_V_MSG(!parent->IsAncestorOf(this), Affine3::Identity(),
                        fmt::format("Node '{}' is not an ancestor of '{}'.", parent->GetName(), GetName()));

    Affine3 relative = Affine3::Identity();
    const Node3D* current = this;
    while (current != nullptr && current != parent) {
        relative = current->GetTransform() * relative;
        current = current->GetParentNode3D();
    }

    const auto* ancestor_3d = Object::PointerCastTo<Node3D>(parent);
    if (current == nullptr && ancestor_3d != nullptr) {
        // A plain Node broke transform inheritance. Both chains now have a world-space root.
        Affine3 ancestor_world = ancestor_3d->GetTransform();
        for (auto* p = ancestor_3d->GetParentNode3D(); p != nullptr; p = p->GetParentNode3D()) {
            ancestor_world = p->GetTransform() * ancestor_world;
        }
        return ancestor_world.inverse() * relative;
    }

    return relative;
}

void Node3D::Rotate(const Vector3 &axis, RealType angle) {
    Affine3 t = GetTransform();
    t.linear() = AngleAxis(angle, axis.normalized()) * t.linear();
    SetTransform(t);
}

void Node3D::RotateLocal(const Vector3 &axis, RealType angle) {
    Affine3 t = GetTransform();
    t.linear() = t.linear() * AngleAxis(angle, axis.normalized());
    SetTransform(t);
}

void Node3D::RotateX(RealType angle) {
    Affine3 t = GetTransform();
    t.linear() = AngleAxis(angle, Vector3::UnitX()) * t.linear();
    SetTransform(t);
}

void Node3D::RotateY(RealType angle) {
    Affine3 t = GetTransform();
    t.linear() = AngleAxis(angle, Vector3::UnitY()) * t.linear();
    SetTransform(t);
}

void Node3D::RotateZ(RealType angle) {
    Affine3 t = GetTransform();
    t.linear() = AngleAxis(angle, Vector3::UnitZ()) * t.linear();
    SetTransform(t);
}

void Node3D::Translate(const Vector3 &offset) {
    const Affine3 t = GetTransform();
    SetPosition(t.translation() + t.linear() * offset);
}

void Node3D::TranslateLocal(const Vector3 &offset) {
    SetPosition(local_transform_.translation() + offset);
}

void Node3D::Scale(const Vector3 &ratio) {
    Affine3 t = GetTransform();
    t.linear() = ratio.asDiagonal() * t.linear();
    SetTransform(t);
}

void Node3D::ScaleLocal(const Vector3 &ratio) {
    if (euler_degrees_cache_.has_value()) {
        SetScale(scale_.cwiseProduct(ratio));
        return;
    }
    Affine3 t = GetTransform();
    t.scale(ratio);
    SetTransform(t);
}

Vector3 Node3D::ToLocal(const Vector3 &global) const {
    return GetGlobalTransform().inverse() * global;
}

Vector3 Node3D::ToGlobal(const Vector3 &local) const {
    return GetGlobalTransform() * local;
}

void Node3D::SetNotifyTransform(bool enabled) {
    notify_transform_ = enabled;
}

bool Node3D::IsTransformNotificationEnabled() const {
    return notify_transform_;
}

void Node3D::SetNotifyLocalTransform(bool enabled) {
    notify_local_transform_ = enabled;
}

bool Node3D::IsLocalTransformNotificationEnabled() const {
    return notify_local_transform_;
}

void Node3D::SetIdentity() {
    SetTransform(Affine3::Identity());
}

void Node3D::SetVisible(bool visible) {
    if (visible_ == visible)
        return;

    visible_ = visible;

    if (!IsInsideTree())
        return;
    // todo: PropagateVisibilityChange();
}

void Node3D::Show() {
    SetVisible(true);
}

void Node3D::Hide() {
    SetVisible(false);
}

bool Node3D::IsVisible() const {
    return visible_;
}

bool Node3D::IsVisibleInTree() const {
    const Node3D *s = this;

    while (s) {
        if (!s->visible_) {
            return false;
        }
        s = s->parent_;
    }

    return true;
}

//void Node3D::ForceUpdateTransform() {
//    ERR_FAIL_COND(!IsInsideTree());
//
//    // todo: update change list
//
//    Notification(NotificationType::TransformChanged);
//}

void Node3D::SetVisibilityParent(const NodePath &path) {
    visibility_parent_path_ = path;

    if (IsInsideTree()) {
        // todo: update visibility parent
    }
}

NodePath Node3D::GetVisibilityParent() const {
    return visibility_parent_path_;
}


} // End of namespace gobot

GOBOT_REGISTRATION {

    Class_<Node3D>("Node3D")
            .constructor()(CtorAsRawPtr)
            .property("position", &Node3D::GetPosition, &Node3D::SetPosition)(
                    AddMetaPropertyInfo(PropertyInfo().SetRestorePriority(0)))
            .property("rotation_degrees", &Node3D::GetEulerDegree, &Node3D::SetEulerDegree)(
                    AddMetaPropertyInfo(PropertyInfo().SetRestorePriority(0)))
            .property("scale", &Node3D::GetScale, &Node3D::SetScale)(
                    AddMetaPropertyInfo(PropertyInfo().SetRestorePriority(0)))
            .property("visible", &Node3D::IsVisible, &Node3D::SetVisible);

};
