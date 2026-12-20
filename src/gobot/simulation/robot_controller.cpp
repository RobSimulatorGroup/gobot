/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/simulation/robot_controller.hpp"

#include <algorithm>
#include <utility>

#include <fmt/format.h>

#include "gobot/core/robotics_types.hpp"
#include "gobot/physics/joint_controller.hpp"

namespace gobot {
namespace {

const PhysicsRobotSnapshot* FindRobotSnapshot(const PhysicsSceneSnapshot& snapshot,
                                              const std::string& robot_name) {
    for (const PhysicsRobotSnapshot& robot_snapshot : snapshot.robots) {
        if (robot_snapshot.name == robot_name) {
            return &robot_snapshot;
        }
    }
    return nullptr;
}

const PhysicsRobotState* FindRobotState(const PhysicsSceneState& state,
                                        const std::string& robot_name) {
    for (const PhysicsRobotState& robot_state : state.robots) {
        if (robot_state.name == robot_name) {
            return &robot_state;
        }
    }
    return nullptr;
}

} // namespace

RobotController::RobotController(Ref<PhysicsWorld> world,
                                 std::string entity_name,
                                 std::weak_ptr<const SessionState> session_state,
                                 std::uint64_t session_generation)
    : world_(std::move(world)),
      entity_name_(std::move(entity_name)),
      session_state_(std::move(session_state)),
      session_generation_(session_generation) {
}

bool RobotController::IsValid() const {
    const std::shared_ptr<const SessionState> session_state = session_state_.lock();
    return world_.IsValid() &&
           session_state != nullptr &&
           session_state->generation.load(std::memory_order_acquire) == session_generation_;
}

const std::string& RobotController::GetLastError() const {
    return last_error_;
}

bool RobotController::SetJointPositionTarget(const std::string& joint_name, RealType target_position) {
    return SetJointControl(joint_name, PhysicsJointControlMode::Position, target_position);
}

bool RobotController::SetJointPositionTargets(const std::vector<std::string>& joint_names,
                                              const std::vector<RealType>& target_positions) {
    if (!EnsureReady()) {
        return false;
    }
    if (joint_names.size() != target_positions.size()) {
        SetLastError(fmt::format("Robot '{}' expected {} joint position target value(s), got {}.",
                                 entity_name_,
                                 joint_names.size(),
                                 target_positions.size()));
        return false;
    }
    for (std::size_t index = 0; index < joint_names.size(); ++index) {
        if (!world_->SetJointControl(entity_name_,
                                     joint_names[index],
                                     PhysicsJointControlMode::Position,
                                     target_positions[index])) {
            SetLastError(world_->GetLastError());
            return false;
        }
    }

    last_error_.clear();
    return true;
}

bool RobotController::SetJointVelocityTarget(const std::string& joint_name, RealType target_velocity) {
    return SetJointControl(joint_name, PhysicsJointControlMode::Velocity, target_velocity);
}

bool RobotController::SetJointEffortTarget(const std::string& joint_name, RealType target_effort) {
    return SetJointControl(joint_name, PhysicsJointControlMode::Effort, target_effort);
}

bool RobotController::SetJointPassive(const std::string& joint_name) {
    return SetJointControl(joint_name, PhysicsJointControlMode::Passive, 0.0);
}

bool RobotController::SetJointCommand(const std::string& joint_name, const JointControllerCommand& command) {
    if (!EnsureReady()) {
        return false;
    }
    if (!world_->SetJointCommand(entity_name_, joint_name, command)) {
        SetLastError(world_->GetLastError());
        return false;
    }
    last_error_.clear();
    return true;
}

bool RobotController::SetEnvironmentJointCommand(std::size_t environment_index,
                                                 const std::string& joint_name,
                                                 const JointControllerCommand& command) {
    if (!EnsureReady()) {
        return false;
    }
    if (!world_->SetEnvironmentJointCommand(environment_index, entity_name_, joint_name, command)) {
        SetLastError(world_->GetLastError());
        return false;
    }
    last_error_.clear();
    return true;
}

bool RobotController::SetJointGains(const std::string& joint_name, const JointControllerGains& gains) {
    if (!EnsureReady()) {
        return false;
    }
    if (!world_->SetJointGains(entity_name_, joint_name, gains)) {
        SetLastError(world_->GetLastError());
        return false;
    }
    last_error_.clear();
    return true;
}

bool RobotController::SetEnvironmentJointGains(std::size_t environment_index,
                                               const std::string& joint_name,
                                               const JointControllerGains& gains) {
    if (!EnsureReady()) {
        return false;
    }
    if (!world_->SetEnvironmentJointGains(environment_index, entity_name_, joint_name, gains)) {
        SetLastError(world_->GetLastError());
        return false;
    }
    last_error_.clear();
    return true;
}

bool RobotController::ClearJointGains(const std::string& joint_name) {
    if (!EnsureReady()) {
        return false;
    }
    if (!world_->ClearJointGains(entity_name_, joint_name)) {
        SetLastError(world_->GetLastError());
        return false;
    }
    last_error_.clear();
    return true;
}

bool RobotController::ClearEnvironmentJointGains(std::size_t environment_index,
                                                 const std::string& joint_name) {
    if (!EnsureReady()) {
        return false;
    }
    if (!world_->ClearEnvironmentJointGains(environment_index, entity_name_, joint_name)) {
        SetLastError(world_->GetLastError());
        return false;
    }
    last_error_.clear();
    return true;
}

bool RobotController::ResetJointState(const std::string& joint_name, RealType position, RealType velocity) {
    if (!EnsureReady()) {
        return false;
    }

    if (!world_->ResetJointState(entity_name_, joint_name, position, velocity)) {
        SetLastError(world_->GetLastError());
        return false;
    }

    last_error_.clear();
    return true;
}

bool RobotController::ResetEnvironmentJointState(std::size_t environment_index,
                                                 const std::string& joint_name,
                                                 RealType position,
                                                 RealType velocity) {
    if (!EnsureReady()) {
        return false;
    }

    if (!world_->ResetEnvironmentJointState(environment_index, entity_name_, joint_name, position, velocity)) {
        SetLastError(world_->GetLastError());
        return false;
    }

    last_error_.clear();
    return true;
}

bool RobotController::SetEnvironmentJointPositionTarget(std::size_t environment_index,
                                                        const std::string& joint_name,
                                                        RealType target_position) {
    return SetEnvironmentJointControl(environment_index,
                                      joint_name,
                                      PhysicsJointControlMode::Position,
                                      target_position);
}

bool RobotController::SetNormalizedJointPositionTargets(const std::vector<RealType>& action) {
    if (!EnsureReady()) {
        return false;
    }

    const PhysicsRobotSnapshot* robot_snapshot =
            FindRobotSnapshot(world_->GetSceneSnapshot(), entity_name_);
    const PhysicsRobotState* robot_state =
            FindRobotState(world_->GetSceneState(), entity_name_);
    if (robot_snapshot == nullptr || robot_state == nullptr) {
        SetLastError(fmt::format("Cannot set normalized action for missing robot '{}'.", entity_name_));
        return false;
    }

    std::size_t action_index = 0;
    for (std::size_t joint_index = 0; joint_index < robot_snapshot->joints.size(); ++joint_index) {
        if (joint_index >= robot_state->joints.size()) {
            continue;
        }

        const PhysicsJointSnapshot& joint_snapshot = robot_snapshot->joints[joint_index];
        const PhysicsJointState& joint_state = robot_state->joints[joint_index];
        const auto joint_type = static_cast<JointType>(joint_snapshot.joint_type);
        if (joint_type != JointType::Revolute &&
            joint_type != JointType::Continuous &&
            joint_type != JointType::Prismatic) {
            continue;
        }

        if (action_index >= action.size()) {
            SetLastError(fmt::format("Robot '{}' expected at least {} joint action value(s), got {}.",
                                     entity_name_,
                                     action_index + 1,
                                     action.size()));
            return false;
        }

        JointControllerLimits limits = MakeJointControllerLimits(joint_snapshot);
        if (joint_type == JointType::Continuous) {
            limits.has_position_limits = false;
        }

        const RealType target_position =
                JointController::MapNormalizedActionToTargetPosition(action[action_index],
                                                                     limits,
                                                                     joint_state.position,
                                                                     1.0);
        if (!world_->SetJointControl(entity_name_,
                                     joint_state.joint_name,
                                     PhysicsJointControlMode::Position,
                                     target_position)) {
            SetLastError(world_->GetLastError());
            return false;
        }

        ++action_index;
    }

    if (action_index < action.size()) {
        SetLastError(fmt::format("Robot '{}' expected {} joint action value(s), got {}.",
                                 entity_name_,
                                 action_index,
                                 action.size()));
        return false;
    }

    last_error_.clear();
    return true;
}

bool RobotController::SetNormalizedJointPositionTargets(const std::vector<std::string>& joint_names,
                                                        const std::vector<RealType>& action) {
    if (!EnsureReady()) {
        return false;
    }

    if (joint_names.size() != action.size()) {
        SetLastError(fmt::format("Robot '{}' expected {} named joint action value(s), got {}.",
                                 entity_name_,
                                 joint_names.size(),
                                 action.size()));
        return false;
    }

    const PhysicsRobotSnapshot* robot_snapshot =
            FindRobotSnapshot(world_->GetSceneSnapshot(), entity_name_);
    const PhysicsRobotState* robot_state =
            FindRobotState(world_->GetSceneState(), entity_name_);
    if (robot_snapshot == nullptr || robot_state == nullptr) {
        SetLastError(fmt::format("Cannot set normalized action for missing robot '{}'.", entity_name_));
        return false;
    }

    for (std::size_t action_index = 0; action_index < joint_names.size(); ++action_index) {
        const std::string& joint_name = joint_names[action_index];
        const auto snapshot_iter = std::find_if(robot_snapshot->joints.begin(),
                                                robot_snapshot->joints.end(),
                                                [&joint_name](const PhysicsJointSnapshot& joint_snapshot) {
                                                    return joint_snapshot.name == joint_name;
                                                });
        const auto state_iter = std::find_if(robot_state->joints.begin(),
                                             robot_state->joints.end(),
                                             [&joint_name](const PhysicsJointState& joint_state) {
                                                 return joint_state.joint_name == joint_name;
                                             });
        if (snapshot_iter == robot_snapshot->joints.end() || state_iter == robot_state->joints.end()) {
            SetLastError(fmt::format("Robot '{}' has no joint named '{}'.", entity_name_, joint_name));
            return false;
        }

        const auto joint_type = static_cast<JointType>(snapshot_iter->joint_type);
        if (joint_type != JointType::Revolute &&
            joint_type != JointType::Continuous &&
            joint_type != JointType::Prismatic) {
            SetLastError(fmt::format("Robot '{}' joint '{}' is not controllable by normalized position action.",
                                     entity_name_,
                                     joint_name));
            return false;
        }

        JointControllerLimits limits = MakeJointControllerLimits(*snapshot_iter);
        if (joint_type == JointType::Continuous) {
            limits.has_position_limits = false;
        }

        const RealType target_position =
                JointController::MapNormalizedActionToTargetPosition(action[action_index],
                                                                     limits,
                                                                     state_iter->position,
                                                                     1.0);
        if (!world_->SetJointControl(entity_name_,
                                     state_iter->joint_name,
                                     PhysicsJointControlMode::Position,
                                     target_position)) {
            SetLastError(world_->GetLastError());
            return false;
        }
    }

    last_error_.clear();
    return true;
}

bool RobotController::EnsureReady() {
    if (!world_.IsValid()) {
        SetLastError("Robot controller is not bound to a simulation world.");
        return false;
    }

    const std::shared_ptr<const SessionState> session_state = session_state_.lock();
    if (session_state == nullptr ||
        session_state->generation.load(std::memory_order_acquire) != session_generation_) {
        SetLastError("Robot controller session is no longer active.");
        return false;
    }

    if (!world_->IsAvailable()) {
        SetLastError(world_->GetLastError());
        return false;
    }

    return true;
}

bool RobotController::SetJointControl(const std::string& joint_name,
                                      PhysicsJointControlMode control_mode,
                                      RealType target) {
    if (!EnsureReady()) {
        return false;
    }

    if (!world_->SetJointControl(entity_name_, joint_name, control_mode, target)) {
        SetLastError(world_->GetLastError());
        return false;
    }

    last_error_.clear();
    return true;
}

bool RobotController::SetEnvironmentJointControl(std::size_t environment_index,
                                                 const std::string& joint_name,
                                                 PhysicsJointControlMode control_mode,
                                                 RealType target) {
    if (!EnsureReady()) {
        return false;
    }

    if (!world_->SetEnvironmentJointControl(environment_index,
                                            entity_name_,
                                            joint_name,
                                            control_mode,
                                            target)) {
        SetLastError(world_->GetLastError());
        return false;
    }

    last_error_.clear();
    return true;
}

void RobotController::SetLastError(std::string error) {
    last_error_ = std::move(error);
}

} // namespace gobot
