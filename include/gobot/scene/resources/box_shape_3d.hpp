/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/core/math/geometry.hpp"
#include "gobot/scene/resources/shape_3d.hpp"

namespace gobot {

class GOBOT_EXPORT BoxShape3D : public Shape3D {
    GOBCLASS(BoxShape3D, Shape3D);
public:
    BoxShape3D();

    void SetSize(const Vector3& size);

    const Vector3& GetSize() const;

    [[nodiscard]] bool ShouldCloneForRuntimeScene() const override { return true; }

    [[nodiscard]] bool ValidatePropertyValue(
            const std::string& property_name,
            const Variant& value,
            Variant* out_accepted_value = nullptr) const override;

private:
    Vector3 size_{Vector3::Ones()};
};

}
