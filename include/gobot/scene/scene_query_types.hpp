/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <string>

namespace gobot {

enum class NodeTypeMatchMode {
    IncludeDerived,
    ExactOnly
};

struct NodeGroupInfo {
    std::string name;
    bool persistent = false;
    bool runtime = false;

    bool operator==(const NodeGroupInfo&) const = default;
};

} // namespace gobot
