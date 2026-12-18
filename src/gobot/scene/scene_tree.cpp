/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 22-11-20
 * This file is modified by Zikun Yu, 23-1-20
 * SPDX-License-Identifier: Apache-2.0
 */


#include "gobot/scene/scene_tree.hpp"
#include "gobot/core/profile.hpp"
#include "gobot/error_macros.hpp"

namespace gobot {

void SceneTree::Initialize()
{
    ERR_FAIL_COND(!root_);
    if (root_->GetTreeOrNull() != this) {
        root_->SetTree(this);
    }
    MainLoop::Initialize();
}

void SceneTree::Finalize()
{
    MainLoop::Finalize();
    physics_process_driver_ = nullptr;

    if (root_) {
        root_->SetTree(nullptr);
        root_->PropagateAfterExitTree();
        Node::Delete(root_);
        root_ = nullptr;
    }
}

int SceneTree::GetNodeCount() const {
    return node_count_;
}

SceneTree::SceneTree() {
    root_ = Node::New<Node>();
    root_->SetName("root");
}

void SceneTree::RequestQuit() {
    quit_requested_ = true;
}

void SceneTree::ConfirmQuit() {
    quit_requested_ = false;
    quit_ = true;
}

void SceneTree::CancelQuit() {
    quit_requested_ = false;
}

bool SceneTree::PhysicsProcess(double time) {
    GOBOT_PROFILE_ZONE("SceneTree::PhysicsProcess");
    if (root_ == nullptr) {
        return quit_;
    }
    // Keep the current driver alive if a notification replaces it reentrantly.
    const PhysicsProcessDriver driver = physics_process_driver_;
    if (driver) {
        driver(time, [this](double delta) { NotifyPhysicsProcess(delta); });
    } else {
        NotifyPhysicsProcess(time);
    }
    return quit_;
}

void SceneTree::SetPhysicsProcessDriver(PhysicsProcessDriver driver) {
    physics_process_driver_ = std::move(driver);
}

bool SceneTree::Process(double time) {
    GOBOT_PROFILE_ZONE("SceneTree::Process");
    if (root_ == nullptr) {
        return quit_;
    }
    process_time_ = time;

    MainLoop::Process(time);

    // TODO(wqq): Do we need group
    {
        GOBOT_PROFILE_ZONE("SceneTree::ProcessCallbacks");
        root_->PropagateNotification(NotificationType::Process);
    }

    return quit_;
}

void SceneTree::NotifyPhysicsProcess(double time) {
    GOBOT_PROFILE_ZONE("SceneTree::NotifyPhysicsProcess");
    physics_process_time_ = time;
    if (root_ != nullptr) {
        root_->PropagateNotification(NotificationType::PhysicsProcess);
    }
}

SceneTree::~SceneTree() {
    physics_process_driver_ = nullptr;
    if (root_) {
        root_->SetTree(nullptr);
        root_->PropagateAfterExitTree();
        Node::Delete(root_);
        root_ = nullptr;
    }
}

} // End of namespace gobot
