/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/core/math/geometry.hpp"
#include "gobot/scene/resources/shape_3d.hpp"

namespace gobot {

class GOBOT_EXPORT CapsuleShape3D : public Shape3D {
    GOBCLASS(CapsuleShape3D, Shape3D);

public:
    CapsuleShape3D();

    void SetRadius(RealType radius);

    RealType GetRadius() const;

    void SetHeight(RealType height);

    RealType GetHeight() const;

    [[nodiscard]] bool ShouldCloneForRuntimeScene() const override { return true; }

    [[nodiscard]] bool ValidatePropertyValue(
            const std::string& property_name,
            const Variant& value,
            Variant* out_accepted_value = nullptr) const override;

private:
    RealType radius_{0.5};
    RealType height_{1.0};
};

} // namespace gobot
