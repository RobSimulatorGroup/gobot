#pragma once

#include "gobot/physics/physics_types.hpp"

namespace gobot {

// Immutable after publication. Retaining a frame never retains a live physics world.
struct SimulationStateFrame {
    std::uint64_t epoch = 0;
    std::uint64_t tick = 0;
    RealType simulation_time = 0;
    PhysicsStepResult step;
    PhysicsSceneState state;
    // True when `state` contains authoritative full scene physics state (robots/joints/links)
    // captured for this exact step. False for clock-only or partial (e.g., contact-only) frames,
    // so consumers must never treat empty `state.robots` as zero joint positions or zero efforts.
    bool has_full_physics_state = true;
    // True when `state.contacts` was authoritatively captured for this step.
    bool has_contact_state = true;
};

} // namespace gobot
