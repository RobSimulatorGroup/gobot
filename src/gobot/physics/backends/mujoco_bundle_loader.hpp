/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <memory>
#include <vector>

#include "gobot/physics/physics_bundle_contract.hpp"
#include "mujoco_compiled_model.hpp"

namespace gobot::mujoco_detail {

#ifdef GOBOT_HAS_MUJOCO
struct DataDeleter {
    void operator()(mjData* data) const { mj_deleteData(data); }
};

// Loads an already-verified in-memory compiled MJCF XML strictly via mjVFS (never re-reading disk),
// validates structural correspondence against the descriptor contract, restores the authoritative
// initial_state without mutating qpos0, cross-checks any named "initial_state" keyframe, and runs
// mj_forward() at t=0 without advancing simulation time.
bool LoadAndVerifyBundleModel(const PhysicsBundleContract& contract,
                              std::unique_ptr<mjModel, ModelDeleter>* out_model,
                              std::unique_ptr<mjData, DataDeleter>* out_data,
                              PhysicsBundleVerificationReport* out_report,
                              std::vector<int>* out_dynamic_eq_ids = nullptr);
#endif

bool VerifyCompiledBundle(const PhysicsBundleContract& contract,
                          PhysicsBundleVerificationReport* out_report);

} // namespace gobot::mujoco_detail
