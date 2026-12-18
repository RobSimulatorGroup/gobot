/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 22-11-20
 * This file is modified by Zikun Yu, 23-1-20
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/core/object.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/core/os/main_loop.hpp"

#include <functional>

namespace gobot {

class Node;

class GOBOT_EXPORT SceneTree : public MainLoop {
    GOBCLASS(SceneTree, MainLoop)
public:
    using PhysicsNotification = std::function<void(double)>;
    using PhysicsProcessDriver = std::function<void(double, const PhysicsNotification&)>;

    SceneTree();

    ~SceneTree() override;

    [[nodiscard]] FORCE_INLINE Node* GetRoot() const { return root_; }

    [[nodiscard]] int GetNodeCount() const;

    void Initialize() override;

    void Finalize() override;

    bool PhysicsProcess(double time) override;

    void SetPhysicsProcessDriver(PhysicsProcessDriver driver);

    bool Process(double time) override;

    void RequestQuit();

    void ConfirmQuit();

    void CancelQuit();

    [[nodiscard]] FORCE_INLINE bool IsQuitRequested() const { return quit_requested_; }

    [[nodiscard]] FORCE_INLINE double GetPhysicsProcessTime() const { return physics_process_time_; }

    [[nodiscard]] FORCE_INLINE double GetProcessTime() const { return process_time_; }

private:
    void NotifyPhysicsProcess(double time);

private:
    friend class Node;

    bool quit_ = false;
    bool quit_requested_ = false;

    Node* root_ = nullptr;
    int node_count_ = 0;

    double physics_process_time_ = 0.0;
    double process_time_ = 0.0;
    PhysicsProcessDriver physics_process_driver_;
};

}
