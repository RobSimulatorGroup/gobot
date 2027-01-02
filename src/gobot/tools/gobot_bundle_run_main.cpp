/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

#include <cxxopts.hpp>

#include "gobot/core/config/engine.hpp"
#include "gobot/log.hpp"
#include "gobot/physics/physics_server.hpp"
#include "gobot/scene/scene_bundle_reader.hpp"
#include "gobot/scene/scene_descriptor.hpp"
#include "gobot/simulation/scene_bundle_runtime.hpp"

namespace {

enum class BundleRunExitCode : int {
    Ok = 0,
    Error = 1,
    InvalidArguments = 2,
    DeterminismCheckFailed = 3,
};

constexpr std::uint32_t kBundleRunSchemaVersion = 1;

void ConfigureDiagnosticsToStderrBeforeInit() {
    auto default_stderr_sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
    default_stderr_sink->set_pattern("[%T] [%@]: %v");
    spdlog::set_default_logger(
            std::make_shared<spdlog::logger>("gobot_bundle_run_default", std::move(default_stderr_sink)));
    gobot::Logger::SetDefaultConsoleStream(gobot::LoggerConsoleStream::Stderr);
    gobot::Logger::SetFileLoggingEnabled(false);
}

void EnsureEngineLogsOnStderr() {
    auto logger = gobot::Logger::GetInstance().GetLogger();
    if (!logger) {
        return;
    }
    auto stderr_sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
    stderr_sink->set_pattern("[%T] [%@]: %v");
    auto& sinks = logger->sinks();
    sinks.clear();
    sinks.push_back(std::move(stderr_sink));
}

void PrintTopLevelHelp(std::ostream& os) {
    os << "Standalone headless Gobot Scene Bundle v1 runtime CLI.\n"
       << "\n"
       << "Usage:\n"
       << "  gobot_bundle_run info [--json]\n"
       << "  gobot_bundle_run verify --bundle <dir> [--allow-f32] [--keyframe-tol <tol>] [--no-physics-check] [--json]\n"
       << "  gobot_bundle_run run --bundle <dir> [--steps <N>] [--pause-at <K>] [--reset-check]\n"
       << "                       [--record-trajectory] [--include-generalized-state]\n"
       << "                       [--controls <file.json>] [--allow-truncated-controls]\n"
       << "                       [--json-out <path>] [--allow-f32] [--keyframe-tol <tol>] [--json]\n"
       << "\n"
       << "Exit codes:\n"
       << "  0  Success\n"
       << "  1  Runtime, verification, precision, backend, or I/O error\n"
       << "  2  CLI argument or control-schedule schema error\n"
       << "  3  Determinism check failed (--reset-check or --pause-at)\n"
       << "\n"
       << "Run `gobot_bundle_run <subcommand> --help` for subcommand options.\n";
}

bool WriteTextFileAtomic(const std::filesystem::path& target,
                         const std::string& content,
                         std::string* out_error) {
    std::error_code ec;
    if (target.has_parent_path() && !target.parent_path().empty()) {
        std::filesystem::create_directories(target.parent_path(), ec);
        if (ec) {
            if (out_error) {
                *out_error = "Failed to create parent directory '" + target.parent_path().string() +
                             "': " + ec.message();
            }
            return false;
        }
    }

    std::string suffix = ".gobot_tmp";
#ifndef _WIN32
    suffix += "." + std::to_string(static_cast<long>(::getpid()));
#endif
    const std::filesystem::path tmp_path = target.string() + suffix;
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            if (out_error) {
                *out_error = "Failed to open temporary output file '" + tmp_path.string() + "'.";
            }
            return false;
        }
        ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
        ofs.flush();
        if (!ofs.good()) {
            if (out_error) {
                *out_error = "Failed while writing temporary output file '" + tmp_path.string() + "'.";
            }
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
    }
    std::filesystem::rename(tmp_path, target, ec);
    if (ec) {
        if (out_error) {
            *out_error = "Failed to move output file into '" + target.string() + "': " + ec.message();
        }
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        return false;
    }
    return true;
}

bool ParseJointControlModeString(const std::string& raw, gobot::PhysicsJointControlMode* out) {
    std::string lower = raw;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    if (lower == "passive") {
        *out = gobot::PhysicsJointControlMode::Passive;
        return true;
    }
    if (lower == "position") {
        *out = gobot::PhysicsJointControlMode::Position;
        return true;
    }
    if (lower == "velocity") {
        *out = gobot::PhysicsJointControlMode::Velocity;
        return true;
    }
    if (lower == "effort") {
        *out = gobot::PhysicsJointControlMode::Effort;
        return true;
    }
    return false;
}

bool ParseFiniteDoubleField(const gobot::Json& obj,
                            const char* key,
                            double* out,
                            std::string* out_error) {
    if (!obj.contains(key) || !obj[key].is_number()) {
        if (out_error) *out_error = std::string("Missing or non-numeric field '") + key + "'.";
        return false;
    }
    const double val = obj[key].get<double>();
    if (!std::isfinite(val)) {
        if (out_error) *out_error = std::string("Field '") + key + "' must be finite.";
        return false;
    }
    *out = val;
    return true;
}

bool ParseFiniteArray3Field(const gobot::Json& obj,
                            const char* key,
                            std::array<double, 3>* out,
                            std::string* out_error) {
    if (!obj.contains(key) || !obj[key].is_array() || obj[key].size() != 3) {
        if (out_error) *out_error = std::string("Field '") + key + "' must be a 3-element numeric array.";
        return false;
    }
    for (std::size_t i = 0; i < 3; ++i) {
        if (!obj[key][i].is_number()) {
            if (out_error) *out_error = std::string("Field '") + key + "' elements must be numeric.";
            return false;
        }
        const double v = obj[key][i].get<double>();
        if (!std::isfinite(v)) {
            if (out_error) *out_error = std::string("Field '") + key + "' elements must be finite.";
            return false;
        }
        (*out)[i] = v;
    }
    return true;
}

struct ScheduledControlAction {
    enum class Op {
        SetJointControl,
        SetJointCommand,
        SetJointGains,
        ClearJointGains,
        SetLinkExternalForce,
        ClearExternalForces,
    };

    std::uint64_t tick{0};
    Op op{Op::ClearExternalForces};
    std::string robot;
    std::string joint;
    std::string link;
    gobot::PhysicsJointControlMode control_mode{gobot::PhysicsJointControlMode::Passive};
    double target{0.0};
    gobot::JointControllerCommand command;
    gobot::JointControllerGains gains;
    std::array<double, 3> point_world_m{0.0, 0.0, 0.0};
    std::array<double, 3> force_world_n{0.0, 0.0, 0.0};
};

bool LoadControlScheduleFile(const std::string& path,
                             std::map<std::uint64_t, std::vector<ScheduledControlAction>>* out_by_tick,
                             std::string* out_error) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        if (out_error) *out_error = "Failed to open controls file '" + path + "'.";
        return false;
    }
    gobot::Json doc;
    try {
        ifs >> doc;
    } catch (const std::exception& e) {
        if (out_error) *out_error = "Failed to parse controls JSON '" + path + "': " + e.what();
        return false;
    }
    if (!doc.is_object()) {
        if (out_error) *out_error = "Controls JSON root must be an object.";
        return false;
    }
    if (!doc.contains("schema_version") || !doc["schema_version"].is_number_integer() ||
        doc["schema_version"].get<std::int64_t>() != 1) {
        if (out_error) *out_error = "Controls JSON requires integer 'schema_version': 1.";
        return false;
    }
    if (!doc.contains("actions") || !doc["actions"].is_array()) {
        if (out_error) *out_error = "Controls JSON requires array 'actions'.";
        return false;
    }

    out_by_tick->clear();
    std::size_t idx = 0;
    for (const gobot::Json& item : doc["actions"]) {
        const std::string ctx = "actions[" + std::to_string(idx++) + "]";
        if (!item.is_object()) {
            if (out_error) *out_error = ctx + " must be an object.";
            return false;
        }
        if (!item.contains("tick") || !item["tick"].is_number_integer()) {
            if (out_error) *out_error = ctx + " requires integer 'tick'.";
            return false;
        }
        const std::int64_t tick_signed = item["tick"].get<std::int64_t>();
        if (tick_signed < 0) {
            if (out_error) *out_error = ctx + " 'tick' must be non-negative.";
            return false;
        }
        if (!item.contains("op") || !item["op"].is_string()) {
            if (out_error) *out_error = ctx + " requires string 'op'.";
            return false;
        }

        ScheduledControlAction action;
        action.tick = static_cast<std::uint64_t>(tick_signed);
        const std::string op_str = item["op"].get<std::string>();

        if (op_str == "set_joint_control") {
            action.op = ScheduledControlAction::Op::SetJointControl;
            if (!item.contains("robot") || !item["robot"].is_string() ||
                !item.contains("joint") || !item["joint"].is_string() ||
                !item.contains("mode") || !item["mode"].is_string()) {
                if (out_error) *out_error = ctx + " requires string 'robot', 'joint', and 'mode'.";
                return false;
            }
            action.robot = item["robot"].get<std::string>();
            action.joint = item["joint"].get<std::string>();
            if (!ParseJointControlModeString(item["mode"].get<std::string>(), &action.control_mode)) {
                if (out_error) *out_error = ctx + " has unsupported 'mode'.";
                return false;
            }
            if (!ParseFiniteDoubleField(item, "target", &action.target, out_error)) {
                if (out_error) *out_error = ctx + ": " + *out_error;
                return false;
            }
        } else if (op_str == "set_joint_command") {
            action.op = ScheduledControlAction::Op::SetJointCommand;
            if (!item.contains("robot") || !item["robot"].is_string() ||
                !item.contains("joint") || !item["joint"].is_string() ||
                !item.contains("command") || !item["command"].is_object()) {
                if (out_error) *out_error = ctx + " requires string 'robot', 'joint', and object 'command'.";
                return false;
            }
            action.robot = item["robot"].get<std::string>();
            action.joint = item["joint"].get<std::string>();
            const gobot::Json& cmd_obj = item["command"];
            for (const auto& [k, v] : cmd_obj.items()) {
                if (k == "mode") {
                    if (!v.is_string() || !ParseJointControlModeString(v.get<std::string>(), &action.command.mode)) {
                        if (out_error) *out_error = ctx + ".command.mode is invalid.";
                        return false;
                    }
                } else if (k == "target_position") {
                    double d = 0.0;
                    if (!ParseFiniteDoubleField(cmd_obj, "target_position", &d, out_error)) {
                        return false;
                    }
                    action.command.target_position = static_cast<gobot::RealType>(d);
                } else if (k == "target_velocity") {
                    double d = 0.0;
                    if (!ParseFiniteDoubleField(cmd_obj, "target_velocity", &d, out_error)) {
                        return false;
                    }
                    action.command.target_velocity = static_cast<gobot::RealType>(d);
                } else if (k == "target_effort") {
                    double d = 0.0;
                    if (!ParseFiniteDoubleField(cmd_obj, "target_effort", &d, out_error)) {
                        return false;
                    }
                    action.command.target_effort = static_cast<gobot::RealType>(d);
                } else if (k == "compensate_bias") {
                    if (!v.is_boolean()) {
                        if (out_error) *out_error = ctx + ".command.compensate_bias must be bool.";
                        return false;
                    }
                    action.command.compensate_bias = v.get<bool>();
                } else {
                    if (out_error) *out_error = ctx + ".command has unknown field '" + k + "'.";
                    return false;
                }
            }
        } else if (op_str == "set_joint_gains") {
            action.op = ScheduledControlAction::Op::SetJointGains;
            if (!item.contains("robot") || !item["robot"].is_string() ||
                !item.contains("joint") || !item["joint"].is_string() ||
                !item.contains("gains") || !item["gains"].is_object()) {
                if (out_error) *out_error = ctx + " requires string 'robot', 'joint', and object 'gains'.";
                return false;
            }
            action.robot = item["robot"].get<std::string>();
            action.joint = item["joint"].get<std::string>();
            const gobot::Json& g_obj = item["gains"];
            for (const auto& [k, v] : g_obj.items()) {
                double d = 0.0;
                if (!ParseFiniteDoubleField(g_obj, k.c_str(), &d, out_error)) {
                    return false;
                }
                if (k == "position_stiffness") {
                    action.gains.position_stiffness = static_cast<gobot::RealType>(d);
                } else if (k == "velocity_damping") {
                    action.gains.velocity_damping = static_cast<gobot::RealType>(d);
                } else if (k == "integral_gain") {
                    action.gains.integral_gain = static_cast<gobot::RealType>(d);
                } else if (k == "integral_limit") {
                    action.gains.integral_limit = static_cast<gobot::RealType>(d);
                } else {
                    if (out_error) *out_error = ctx + ".gains has unknown field '" + k + "'.";
                    return false;
                }
            }
        } else if (op_str == "clear_joint_gains") {
            action.op = ScheduledControlAction::Op::ClearJointGains;
            if (!item.contains("robot") || !item["robot"].is_string() ||
                !item.contains("joint") || !item["joint"].is_string()) {
                if (out_error) *out_error = ctx + " requires string 'robot' and 'joint'.";
                return false;
            }
            action.robot = item["robot"].get<std::string>();
            action.joint = item["joint"].get<std::string>();
        } else if (op_str == "set_link_external_force") {
            action.op = ScheduledControlAction::Op::SetLinkExternalForce;
            if (!item.contains("robot") || !item["robot"].is_string() ||
                !item.contains("link") || !item["link"].is_string()) {
                if (out_error) *out_error = ctx + " requires string 'robot' and 'link'.";
                return false;
            }
            action.robot = item["robot"].get<std::string>();
            action.link = item["link"].get<std::string>();
            if (!ParseFiniteArray3Field(item, "point_world_m", &action.point_world_m, out_error) ||
                !ParseFiniteArray3Field(item, "force_world_n", &action.force_world_n, out_error)) {
                if (out_error) *out_error = ctx + ": " + *out_error;
                return false;
            }
        } else if (op_str == "clear_external_forces") {
            action.op = ScheduledControlAction::Op::ClearExternalForces;
        } else {
            if (out_error) *out_error = ctx + " has unknown op '" + op_str + "'.";
            return false;
        }

        (*out_by_tick)[action.tick].push_back(std::move(action));
    }

    return true;
}

bool ApplyScheduledAction(gobot::SceneBundleRuntime& runtime,
                          const ScheduledControlAction& action,
                          std::string* out_error) {
    bool ok = false;
    switch (action.op) {
        case ScheduledControlAction::Op::SetJointControl:
            ok = runtime.SetJointControl(action.robot, action.joint, action.control_mode, action.target);
            break;
        case ScheduledControlAction::Op::SetJointCommand:
            ok = runtime.SetJointCommand(action.robot, action.joint, action.command);
            break;
        case ScheduledControlAction::Op::SetJointGains:
            ok = runtime.SetJointGains(action.robot, action.joint, action.gains);
            break;
        case ScheduledControlAction::Op::ClearJointGains:
            ok = runtime.ClearJointGains(action.robot, action.joint);
            break;
        case ScheduledControlAction::Op::SetLinkExternalForce:
            ok = runtime.SetLinkExternalForce(
                    action.robot, action.link, action.point_world_m, action.force_world_n);
            break;
        case ScheduledControlAction::Op::ClearExternalForces:
            runtime.ClearExternalForces();
            ok = true;
            break;
    }
    if (!ok && out_error) {
        *out_error = runtime.GetLastError();
    }
    return ok;
}

bool ExactVectorDoubleEqual(const std::vector<double>& a, const std::vector<double>& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}

bool ExactGeneralizedStateEqual(const gobot::PhysicsGeneralizedState& a,
                                const gobot::PhysicsGeneralizedState& b,
                                std::string* out_diff) {
    if (a.sim_time_s != b.sim_time_s) {
        if (out_diff) *out_diff = "sim_time_s differs";
        return false;
    }
    if (!ExactVectorDoubleEqual(a.qpos0, b.qpos0)) {
        if (out_diff) *out_diff = "qpos0 differs";
        return false;
    }
    if (!ExactVectorDoubleEqual(a.qpos, b.qpos)) {
        if (out_diff) *out_diff = "qpos differs";
        return false;
    }
    if (!ExactVectorDoubleEqual(a.qvel, b.qvel)) {
        if (out_diff) *out_diff = "qvel differs";
        return false;
    }
    if (!ExactVectorDoubleEqual(a.ctrl, b.ctrl)) {
        if (out_diff) *out_diff = "ctrl differs";
        return false;
    }
    if (!ExactVectorDoubleEqual(a.act, b.act)) {
        if (out_diff) *out_diff = "act differs";
        return false;
    }
    if (!ExactVectorDoubleEqual(a.qacc, b.qacc)) {
        if (out_diff) *out_diff = "qacc differs";
        return false;
    }
    if (!ExactVectorDoubleEqual(a.qacc_warmstart, b.qacc_warmstart)) {
        if (out_diff) *out_diff = "qacc_warmstart differs";
        return false;
    }
    if (!ExactVectorDoubleEqual(a.qfrc_applied, b.qfrc_applied)) {
        if (out_diff) *out_diff = "qfrc_applied differs";
        return false;
    }
    if (!ExactVectorDoubleEqual(a.xfrc_applied, b.xfrc_applied)) {
        if (out_diff) *out_diff = "xfrc_applied differs";
        return false;
    }
    if (!ExactVectorDoubleEqual(a.mocap_pos, b.mocap_pos)) {
        if (out_diff) *out_diff = "mocap_pos differs";
        return false;
    }
    if (!ExactVectorDoubleEqual(a.mocap_quat, b.mocap_quat)) {
        if (out_diff) *out_diff = "mocap_quat differs";
        return false;
    }
    if (a.dynamic_eq_active != b.dynamic_eq_active) {
        if (out_diff) *out_diff = "dynamic_eq_active differs";
        return false;
    }
    if (a.link_world_poses.size() != b.link_world_poses.size()) {
        if (out_diff) *out_diff = "link_world_poses size differs";
        return false;
    }
    for (std::size_t i = 0; i < a.link_world_poses.size(); ++i) {
        const auto& la = a.link_world_poses[i];
        const auto& lb = b.link_world_poses[i];
        if (la.robot_index != lb.robot_index || la.link_index != lb.link_index ||
            la.position_m != lb.position_m || la.quaternion_wxyz != lb.quaternion_wxyz) {
            if (out_diff) *out_diff = "link_world_poses[" + std::to_string(i) + "] differs";
            return false;
        }
    }
    return true;
}

gobot::Json NormalizedEpisodeObservationJson(const gobot::BundleRuntimeObservation& obs) {
    gobot::Json doc = gobot::SceneBundleRuntime::ToJson(obs);
    doc["episode"] = 0;
    return doc;
}

int RunInfoCommand(int argc, char** argv) {
    cxxopts::Options cli(
            "gobot_bundle_run info",
            "Print build precision, MuJoCo runtime availability, bundle format version, and runtime capabilities.");
    cli.add_options()
            ("json", "Emit machine-readable JSON output (default)",
             cxxopts::value<bool>()->default_value("true"))
            ("h,help", "Print usage");

    cxxopts::ParseResult args;
    try {
        args = cli.parse(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "Error parsing arguments: " << e.what() << "\n" << cli.help() << std::endl;
        return static_cast<int>(BundleRunExitCode::InvalidArguments);
    }
    if (args.count("help") > 0) {
        std::cout << cli.help() << std::endl;
        return static_cast<int>(BundleRunExitCode::Ok);
    }
    if (!args.unmatched().empty()) {
        std::cerr << "Error: unexpected positional argument '" << args.unmatched().front()
                  << "'.\n" << cli.help() << std::endl;
        return static_cast<int>(BundleRunExitCode::InvalidArguments);
    }

    const bool is_f64 = gobot::ReadOnlySceneExtractor::IsDoublePrecisionBuild();
    const bool mujoco_ok = gobot::PhysicsServer::IsBackendAvailable(gobot::PhysicsBackendType::MuJoCoCpu);

    const gobot::Json report{
            {"schema_version", kBundleRunSchemaVersion},
            {"ok", true},
            {"tool", "gobot_bundle_run"},
            {"gobot_version", gobot::Engine::GetVersionString()},
            {"gobot_version_commit", gobot::Engine::GetBuildCommit()},
            {"bundle_format_version", gobot::kReadOnlySceneDescriptorSchemaVersion},
            {"descriptor_schema_version", gobot::kReadOnlySceneDescriptorSchemaVersion},
            {"build_real_precision", std::string(gobot::ReadOnlySceneExtractor::GetBuildRealPrecision())},
            {"is_double_precision_build", is_f64},
            {"real_t_bytes", static_cast<std::uint32_t>(sizeof(gobot::RealType))},
            {"mujoco_enabled", mujoco_ok},
            {"strict_default_precision", "f64"},
            {"capabilities",
             gobot::Json{
                     {"info", true},
                     {"verify_bundle_manifest", true},
                     {"verify_bundle_physics", mujoco_ok},
                     {"run_f64_bundle", mujoco_ok},
                     {"run_f32_preview_bundle", mujoco_ok},
                     {"pause_step_resume", mujoco_ok},
                     {"deterministic_reset", mujoco_ok},
                     {"checkpoint_restore", mujoco_ok},
             }},
    };

    std::cout << report.dump(2) << std::endl;
    return static_cast<int>(BundleRunExitCode::Ok);
}

int RunVerifyCommand(int argc, char** argv) {
    cxxopts::Options cli(
            "gobot_bundle_run verify",
            "Verify a Scene Bundle v1 directory in a single pass (SHA-256, schema v1, precision, and memory-VFS physics/keyframe parity).");
    cli.add_options()
            ("bundle", "Scene bundle directory to verify",
             cxxopts::value<std::string>())
            ("allow-f32", "Allow verifying non-production f32 preview bundles",
             cxxopts::value<bool>()->default_value("false"))
            ("keyframe-tol", "Override model/keyframe cross-check tolerance (<= 0 selects contract default)",
             cxxopts::value<double>()->default_value("0.0"))
            ("no-physics-check", "Skip MuJoCo memory-VFS model/topology/initial_state verification",
             cxxopts::value<bool>()->default_value("false"))
            ("json", "Emit machine-readable JSON output (default)",
             cxxopts::value<bool>()->default_value("true"))
            ("h,help", "Print usage");

    cxxopts::ParseResult args;
    try {
        args = cli.parse(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "Error parsing arguments: " << e.what() << "\n" << cli.help() << std::endl;
        return static_cast<int>(BundleRunExitCode::InvalidArguments);
    }
    if (args.count("help") > 0) {
        std::cout << cli.help() << std::endl;
        return static_cast<int>(BundleRunExitCode::Ok);
    }
    if (!args.unmatched().empty()) {
        std::cerr << "Error: unexpected positional argument '" << args.unmatched().front()
                  << "'.\n" << cli.help() << std::endl;
        return static_cast<int>(BundleRunExitCode::InvalidArguments);
    }
    if (args.count("bundle") == 0) {
        std::cerr << "Error: --bundle is required.\n" << cli.help() << std::endl;
        return static_cast<int>(BundleRunExitCode::InvalidArguments);
    }

    const double keyframe_tol = args["keyframe-tol"].as<double>();
    if (!std::isfinite(keyframe_tol) || keyframe_tol < 0.0) {
        std::cerr << "Error: --keyframe-tol must be finite and non-negative." << std::endl;
        return static_cast<int>(BundleRunExitCode::InvalidArguments);
    }

    EnsureEngineLogsOnStderr();

    const std::string bundle_dir = args["bundle"].as<std::string>();
    gobot::SceneBundleLoadOptions opts;
    opts.allow_f32_preview = args["allow-f32"].as<bool>();
    opts.require_compiled_physics_artifact = true;
    opts.verify_physics_model_and_initial_state = !args["no-physics-check"].as<bool>();
    opts.keyframe_tolerance = keyframe_tol;

    const gobot::SceneBundleLoadResult res = gobot::SceneBundleReader::LoadVerified(bundle_dir, opts);
    gobot::Json report{
            {"schema_version", kBundleRunSchemaVersion},
            {"ok", res.ok},
            {"error_code", gobot::ToString(res.error_code)},
            {"error", res.error},
            {"bundle_dir", bundle_dir},
            {"physics_check_requested", opts.verify_physics_model_and_initial_state},
    };
    if (res.ok) {
        const gobot::VerifiedSceneBundle& b = res.bundle;
        report["descriptor_schema_version"] = b.schema_version;
        report["build_real_precision"] = b.build_real_precision;
        report["manifest_allow_f32_preview"] = b.manifest_allow_f32_preview;
        report["preview_f32"] = b.preview_f32;
        report["gobot_version"] = b.gobot_version;
        report["gobot_commit"] = b.gobot_commit;
        report["source_scene_path"] = b.source_scene_path;
        report["checked_file_count"] = b.checked_file_count;
        report["manifest_sha256"] = b.manifest_sha256;
        report["descriptor_sha256"] = b.descriptor_sha256;
        report["compiled_mujoco_xml_relpath"] = b.compiled_mujoco_xml_relpath;
        report["compiled_mujoco_xml_sha256"] = b.compiled_mujoco_xml_sha256;
        report["has_compiled_physics_artifact"] = b.HasCompiledPhysicsArtifact();
        report["fixed_time_step_s"] = b.descriptor.physics_settings.fixed_time_step_s;
        report["robot_count"] = b.descriptor.robots.size();
        report["physics_verified"] = b.physics_verification.has_value() && b.physics_verification->ok;
        if (b.physics_verification.has_value()) {
            const auto& pv = *b.physics_verification;
            report["physics_verification"] = gobot::Json{
                    {"ok", pv.ok},
                    {"nq", pv.nq},
                    {"nv", pv.nv},
                    {"nu", pv.nu},
                    {"nbody", pv.nbody},
                    {"njoint", pv.njoint},
                    {"ngeom", pv.ngeom},
                    {"nsensor", pv.nsensor},
                    {"nhfield", pv.nhfield},
                    {"has_initial_state_keyframe", pv.has_initial_state_keyframe},
                    {"max_keyframe_qpos_diff", pv.max_keyframe_qpos_diff},
                    {"max_keyframe_qvel_diff", pv.max_keyframe_qvel_diff},
                    {"max_keyframe_ctrl_diff", pv.max_keyframe_ctrl_diff},
                    {"contact_count", pv.contact_count},
            };
        }
    }

    std::cout << report.dump(2) << std::endl;
    if (!res.ok) {
        std::cerr << "Error [" << gobot::ToString(res.error_code) << "]: " << res.error << std::endl;
        return static_cast<int>(BundleRunExitCode::Error);
    }
    return static_cast<int>(BundleRunExitCode::Ok);
}

struct EpisodeExecutionOutput {
    bool ok{false};
    std::string error;
    bool pause_check_executed{false};
    bool pause_check_passed{true};
    std::uint64_t paused_advance_ticks{0};
    std::uint64_t executed_control_actions{0};
    gobot::BundleRuntimeObservation initial_observation;
    gobot::PhysicsGeneralizedState initial_generalized_state;
    gobot::BundleRuntimeObservation final_observation;
    gobot::PhysicsGeneralizedState final_generalized_state;
    std::vector<gobot::BundleRuntimeObservation> trajectory;
    std::vector<gobot::PhysicsGeneralizedState> trajectory_generalized;
};

EpisodeExecutionOutput ExecuteEpisode(
        gobot::SceneBundleRuntime& runtime,
        std::uint64_t steps,
        std::int64_t pause_at,
        const std::map<std::uint64_t, std::vector<ScheduledControlAction>>& actions_by_tick,
        bool record_trajectory,
        bool include_generalized_state) {
    EpisodeExecutionOutput out;
    out.initial_observation = runtime.GetObservation();
    if (!runtime.QueryGeneralizedState(&out.initial_generalized_state)) {
        out.error = "Failed to query initial generalized state.";
        return out;
    }

    if (record_trajectory) {
        out.trajectory.reserve(static_cast<std::size_t>(steps + 1));
        out.trajectory.push_back(out.initial_observation);
        if (include_generalized_state) {
            out.trajectory_generalized.reserve(static_cast<std::size_t>(steps + 1));
            out.trajectory_generalized.push_back(out.initial_generalized_state);
        }
    }

    for (std::uint64_t t = 0; t < steps; ++t) {
        if (const auto it = actions_by_tick.find(t); it != actions_by_tick.end()) {
            for (const ScheduledControlAction& action : it->second) {
                std::string err;
                if (!ApplyScheduledAction(runtime, action, &err)) {
                    out.error = "Control action failed at tick " + std::to_string(t) + ": " + err;
                    return out;
                }
                ++out.executed_control_actions;
            }
        }

        if (pause_at >= 0 && static_cast<std::uint64_t>(pause_at) == t) {
            out.pause_check_executed = true;
            if (!runtime.Pause() || !runtime.IsPaused()) {
                out.pause_check_passed = false;
                out.error = "Failed to enter paused state at --pause-at " + std::to_string(pause_at);
                return out;
            }
            const gobot::BundleRuntimeStepResult paused_adv =
                    runtime.Advance(runtime.GetFixedTimeStep());
            out.paused_advance_ticks = paused_adv.ticks_executed;
            if (!paused_adv.ok || paused_adv.ticks_executed != 0 || runtime.GetTick() != t) {
                out.pause_check_passed = false;
            }
            const gobot::BundleRuntimeStepResult step_res = runtime.Step(1);
            if (!step_res.ok || step_res.ticks_executed != 1 || step_res.faulted || !step_res.state_valid) {
                out.error = "Step failed during pause-step at tick " + std::to_string(t) + ": " + step_res.error;
                return out;
            }
            if (!runtime.Play() || runtime.IsPaused()) {
                out.pause_check_passed = false;
                out.error = "Failed to resume from paused state after --pause-at " + std::to_string(pause_at);
                return out;
            }
        } else {
            const gobot::BundleRuntimeStepResult step_res = runtime.Step(1);
            if (!step_res.ok || step_res.ticks_executed != 1 || step_res.faulted || !step_res.state_valid) {
                out.error = "Step failed at tick " + std::to_string(t) + ": " + step_res.error;
                return out;
            }
        }

        if (record_trajectory) {
            out.trajectory.push_back(runtime.GetObservation());
            if (include_generalized_state) {
                gobot::PhysicsGeneralizedState g;
                if (!runtime.QueryGeneralizedState(&g)) {
                    out.error = "Failed to query generalized state at tick " + std::to_string(t + 1);
                    return out;
                }
                out.trajectory_generalized.push_back(std::move(g));
            }
        }
    }

    if (pause_at >= 0 && static_cast<std::uint64_t>(pause_at) == steps) {
        out.pause_check_executed = true;
        if (!runtime.Pause() || !runtime.IsPaused()) {
            out.pause_check_passed = false;
        } else {
            const gobot::BundleRuntimeStepResult paused_adv =
                    runtime.Advance(runtime.GetFixedTimeStep());
            out.paused_advance_ticks = paused_adv.ticks_executed;
            if (!paused_adv.ok || paused_adv.ticks_executed != 0 || runtime.GetTick() != steps) {
                out.pause_check_passed = false;
            }
        }
    }

    out.final_observation = runtime.GetObservation();
    if (!runtime.QueryGeneralizedState(&out.final_generalized_state)) {
        out.error = "Failed to query final generalized state.";
        return out;
    }
    out.ok = true;
    return out;
}

int RunRunCommand(int argc, char** argv) {
    cxxopts::Options cli(
            "gobot_bundle_run run",
            "Execute a verified Scene Bundle v1 deterministically in headless mode via SceneBundleRuntime.");
    cli.add_options()
            ("bundle", "Scene bundle directory to run",
             cxxopts::value<std::string>())
            ("steps", "Number of fixed-timestep ticks to execute (>= 0)",
             cxxopts::value<std::int64_t>()->default_value("0"))
            ("pause-at", "Optional tick (0 <= K <= steps) at which to exercise Pause -> Advance(dt)==0 -> Step(1) -> Play",
             cxxopts::value<std::int64_t>()->default_value("-1"))
            ("reset-check", "Call Reset() after stepping, re-execute identical inputs, and assert bit-exact repeatability",
             cxxopts::value<bool>()->default_value("false"))
            ("record-trajectory", "Record per-tick observations for ticks 0..steps",
             cxxopts::value<bool>()->default_value("false"))
            ("include-generalized-state", "Include double-precision qpos/qvel/ctrl/act/link_world_poses snapshots",
             cxxopts::value<bool>()->default_value("false"))
            ("controls", "Optional JSON control-action schedule file (schema_version=1)",
             cxxopts::value<std::string>()->default_value(""))
            ("allow-truncated-controls",
             "Allow control-schedule actions with tick >= steps to be skipped during truncated replay",
             cxxopts::value<bool>()->default_value("false"))
            ("json-out", "Write full JSON report atomically to file",
             cxxopts::value<std::string>()->default_value(""))
            ("allow-f32", "Allow running non-production f32 preview bundles",
             cxxopts::value<bool>()->default_value("false"))
            ("strict-sensors", "Reject bundles containing incomplete legacy v1 sensor descriptors",
             cxxopts::value<bool>()->default_value("false"))
            ("keyframe-tol", "Override model/keyframe cross-check tolerance (<= 0 selects contract default)",
             cxxopts::value<double>()->default_value("0.0"))
            ("json", "Emit machine-readable JSON output (default)",
             cxxopts::value<bool>()->default_value("true"))
            ("h,help", "Print usage");

    cxxopts::ParseResult args;
    try {
        args = cli.parse(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "Error parsing arguments: " << e.what() << "\n" << cli.help() << std::endl;
        return static_cast<int>(BundleRunExitCode::InvalidArguments);
    }
    if (args.count("help") > 0) {
        std::cout << cli.help() << std::endl;
        return static_cast<int>(BundleRunExitCode::Ok);
    }
    if (!args.unmatched().empty()) {
        std::cerr << "Error: unexpected positional argument '" << args.unmatched().front()
                  << "'.\n" << cli.help() << std::endl;
        return static_cast<int>(BundleRunExitCode::InvalidArguments);
    }
    if (args.count("bundle") == 0) {
        std::cerr << "Error: --bundle is required.\n" << cli.help() << std::endl;
        return static_cast<int>(BundleRunExitCode::InvalidArguments);
    }

    const std::int64_t steps_signed = args["steps"].as<std::int64_t>();
    if (steps_signed < 0) {
        std::cerr << "Error: --steps must be non-negative." << std::endl;
        return static_cast<int>(BundleRunExitCode::InvalidArguments);
    }
    const std::uint64_t steps = static_cast<std::uint64_t>(steps_signed);

    const std::int64_t pause_at = args["pause-at"].as<std::int64_t>();
    if (args.count("pause-at") > 0 && (pause_at < 0 || pause_at > steps_signed)) {
        std::cerr << "Error: --pause-at must satisfy 0 <= K <= steps." << std::endl;
        return static_cast<int>(BundleRunExitCode::InvalidArguments);
    }

    const double keyframe_tol = args["keyframe-tol"].as<double>();
    if (!std::isfinite(keyframe_tol) || keyframe_tol < 0.0) {
        std::cerr << "Error: --keyframe-tol must be finite and non-negative." << std::endl;
        return static_cast<int>(BundleRunExitCode::InvalidArguments);
    }

    const std::string controls_path = args["controls"].as<std::string>();
    const bool allow_truncated_controls = args["allow-truncated-controls"].as<bool>();
    std::map<std::uint64_t, std::vector<ScheduledControlAction>> actions_by_tick;
    std::uint64_t total_control_actions = 0;
    std::uint64_t unexecuted_control_actions = 0;
    if (!controls_path.empty()) {
        std::string ctrl_err;
        if (!LoadControlScheduleFile(controls_path, &actions_by_tick, &ctrl_err)) {
            std::cerr << "Error loading --controls: " << ctrl_err << std::endl;
            return static_cast<int>(BundleRunExitCode::InvalidArguments);
        }

        std::optional<std::uint64_t> first_out_of_range_tick;
        std::uint64_t max_out_of_range_tick = 0;
        for (const auto& [tick, tick_actions] : actions_by_tick) {
            total_control_actions += static_cast<std::uint64_t>(tick_actions.size());
            if (tick >= steps) {
                unexecuted_control_actions += static_cast<std::uint64_t>(tick_actions.size());
                if (!first_out_of_range_tick.has_value()) {
                    first_out_of_range_tick = tick;
                }
                max_out_of_range_tick = tick;
            }
        }
        if (unexecuted_control_actions > 0 && !allow_truncated_controls) {
            std::cerr << "Error: --controls contains " << unexecuted_control_actions
                      << " action(s) with tick >= --steps (" << steps
                      << ") (first out-of-range tick: " << *first_out_of_range_tick
                      << ", max tick: " << max_out_of_range_tick
                      << "). Increase --steps or pass --allow-truncated-controls to allow truncated replay."
                      << std::endl;
            return static_cast<int>(BundleRunExitCode::InvalidArguments);
        }
    }

    EnsureEngineLogsOnStderr();

    const std::string bundle_dir = args["bundle"].as<std::string>();
    const bool reset_check = args["reset-check"].as<bool>();
    const bool record_trajectory = args["record-trajectory"].as<bool>();
    const bool include_generalized_state = args["include-generalized-state"].as<bool>();
    const std::string json_out_path = args["json-out"].as<std::string>();

    gobot::SceneBundleRuntimeLoadOptions load_opts;
    load_opts.allow_f32_preview = args["allow-f32"].as<bool>();
    load_opts.require_complete_sensor_descriptors = args["strict-sensors"].as<bool>();
    load_opts.keyframe_tolerance = keyframe_tol;
    load_opts.start_paused = true;

    gobot::SceneBundleRuntime runtime;
    const gobot::SceneBundleRuntimeLoadResult load_res = runtime.Load(bundle_dir, load_opts);
    if (!load_res.ok) {
        const gobot::Json err_report{
                {"schema_version", kBundleRunSchemaVersion},
                {"ok", false},
                {"error_code", gobot::ToString(load_res.error_code)},
                {"error", load_res.error},
                {"bundle_dir", bundle_dir},
        };
        std::cout << err_report.dump(2) << std::endl;
        std::cerr << "Error [" << gobot::ToString(load_res.error_code) << "]: "
                  << load_res.error << std::endl;
        return static_cast<int>(BundleRunExitCode::Error);
    }

    const EpisodeExecutionOutput ep0 = ExecuteEpisode(
            runtime,
            steps,
            pause_at,
            actions_by_tick,
            record_trajectory,
            include_generalized_state);
    if (!ep0.ok) {
        const gobot::Json err_report{
                {"schema_version", kBundleRunSchemaVersion},
                {"ok", false},
                {"error_code", "runtime_step_error"},
                {"error", ep0.error},
                {"bundle_dir", bundle_dir},
        };
        std::cout << err_report.dump(2) << std::endl;
        std::cerr << "Error [runtime_step_error]: " << ep0.error << std::endl;
        return static_cast<int>(BundleRunExitCode::Error);
    }

    bool determinism_ok = ep0.pause_check_passed;
    std::string determinism_error;
    if (!ep0.pause_check_passed) {
        determinism_error = "Paused Advance(fixed_dt) unexpectedly executed ticks or failed to hold state.";
    }

    gobot::Json reset_check_json{
            {"requested", reset_check},
            {"passed", true},
            {"trajectory_checked", false},
            {"trajectory_exact", nullptr},
    };

    if (reset_check) {
        if (!runtime.Reset()) {
            const gobot::Json err_report{
                    {"schema_version", kBundleRunSchemaVersion},
                    {"ok", false},
                    {"error_code", "reset_failed"},
                    {"error", runtime.GetLastError()},
                    {"bundle_dir", bundle_dir},
            };
            std::cout << err_report.dump(2) << std::endl;
            std::cerr << "Error [reset_failed]: " << runtime.GetLastError() << std::endl;
            return static_cast<int>(BundleRunExitCode::Error);
        }
        // Restore identical initial pause state (start_paused = true) before episode 1 begins,
        // because Reset() intentionally preserves the caller's play/pause mode while --pause-at
        // may have transitioned episode 0 into Play().
        runtime.Pause();

        const EpisodeExecutionOutput ep1 = ExecuteEpisode(
                runtime,
                steps,
                pause_at,
                actions_by_tick,
                record_trajectory,
                include_generalized_state);
        if (!ep1.ok) {
            const gobot::Json err_report{
                    {"schema_version", kBundleRunSchemaVersion},
                    {"ok", false},
                    {"error_code", "reset_replay_error"},
                    {"error", ep1.error},
                    {"bundle_dir", bundle_dir},
            };
            std::cout << err_report.dump(2) << std::endl;
            std::cerr << "Error [reset_replay_error]: " << ep1.error << std::endl;
            return static_cast<int>(BundleRunExitCode::Error);
        }

        std::string diff_detail;
        const bool episode_incremented =
                (ep1.initial_observation.episode == ep0.initial_observation.episode + 1) &&
                (ep1.final_observation.episode == ep0.final_observation.episode + 1);
        const bool initial_obs_exact =
                NormalizedEpisodeObservationJson(ep0.initial_observation) ==
                NormalizedEpisodeObservationJson(ep1.initial_observation);
        const bool initial_gen_exact = ExactGeneralizedStateEqual(
                ep0.initial_generalized_state, ep1.initial_generalized_state, &diff_detail);
        std::string final_diff;
        const bool final_obs_exact =
                NormalizedEpisodeObservationJson(ep0.final_observation) ==
                NormalizedEpisodeObservationJson(ep1.final_observation);
        const bool final_gen_exact = ExactGeneralizedStateEqual(
                ep0.final_generalized_state, ep1.final_generalized_state, &final_diff);

        const bool trajectory_checked = record_trajectory;
        std::optional<bool> trajectory_exact;
        std::string traj_diff;
        if (trajectory_checked) {
            bool traj_ok = true;
            if (ep0.trajectory.size() != ep1.trajectory.size()) {
                traj_ok = false;
                traj_diff = "trajectory length differs";
            } else if (include_generalized_state &&
                       (ep0.trajectory_generalized.size() != ep0.trajectory.size() ||
                        ep1.trajectory_generalized.size() != ep1.trajectory.size())) {
                traj_ok = false;
                traj_diff = "generalized_state trajectory length differs";
            } else {
                for (std::size_t i = 0; i < ep0.trajectory.size(); ++i) {
                    if (NormalizedEpisodeObservationJson(ep0.trajectory[i]) !=
                        NormalizedEpisodeObservationJson(ep1.trajectory[i])) {
                        traj_ok = false;
                        traj_diff = "observation differs at tick " + std::to_string(i);
                        break;
                    }
                    if (include_generalized_state &&
                        !ExactGeneralizedStateEqual(
                                ep0.trajectory_generalized[i], ep1.trajectory_generalized[i], &traj_diff)) {
                        traj_ok = false;
                        traj_diff = "generalized_state differs at tick " + std::to_string(i) + ": " + traj_diff;
                        break;
                    }
                }
            }
            trajectory_exact = traj_ok;
        }

        const bool trajectory_gate_ok = !trajectory_checked || trajectory_exact.value_or(false);
        const bool reset_passed =
                episode_incremented && initial_obs_exact && initial_gen_exact &&
                final_obs_exact && final_gen_exact && trajectory_gate_ok && ep1.pause_check_passed;

        std::string mismatch_detail;
        if (!episode_incremented) mismatch_detail = "episode counter did not increment by 1";
        else if (!initial_obs_exact) mismatch_detail = "t=0 observation differs after Reset()";
        else if (!initial_gen_exact) mismatch_detail = "t=0 generalized state differs: " + diff_detail;
        else if (!final_obs_exact) mismatch_detail = "final observation differs across reset replay";
        else if (!final_gen_exact) mismatch_detail = "final generalized state differs: " + final_diff;
        else if (trajectory_checked && !trajectory_exact.value_or(false)) mismatch_detail = "trajectory differs: " + traj_diff;
        else if (!ep1.pause_check_passed) mismatch_detail = "pause check failed during reset replay";

        reset_check_json = gobot::Json{
                {"requested", true},
                {"passed", reset_passed},
                {"episode_before", ep0.final_observation.episode},
                {"episode_after", ep1.final_observation.episode},
                {"initial_state_exact", initial_obs_exact && initial_gen_exact},
                {"final_state_exact", final_obs_exact && final_gen_exact},
                {"trajectory_checked", trajectory_checked},
                {"trajectory_exact", trajectory_checked ? gobot::Json(*trajectory_exact) : gobot::Json(nullptr)},
                {"mismatch_detail", mismatch_detail},
        };

        if (!reset_passed) {
            determinism_ok = false;
            determinism_error = "Reset determinism check failed: " + mismatch_detail;
        }
    }

    const gobot::VerifiedSceneBundle* bundle = runtime.GetBundle();
    gobot::Json full_report{
            {"schema_version", kBundleRunSchemaVersion},
            {"ok", determinism_ok},
            {"error_code", determinism_ok ? "ok" : "determinism_check_failed"},
            {"error", determinism_error},
            {"bundle_dir", bundle_dir},
            {"build_real_precision", std::string(gobot::ReadOnlySceneExtractor::GetBuildRealPrecision())},
            {"bundle_real_precision", bundle != nullptr ? bundle->build_real_precision : std::string{}},
            {"preview_f32", ep0.final_observation.preview_f32},
            {"bundle_digest", ep0.final_observation.bundle_digest},
            {"descriptor_sha256", ep0.final_observation.descriptor_sha256},
            {"compiled_xml_sha256", ep0.final_observation.compiled_xml_sha256},
            {"fixed_time_step_s", ep0.final_observation.fixed_time_step_s},
            {"steps_requested", steps},
            {"ticks_executed", ep0.final_observation.tick},
            {"sim_time_s", ep0.final_observation.sim_time_s},
            {"episode", ep0.final_observation.episode},
            {"pause_check",
             gobot::Json{
                     {"requested", pause_at >= 0},
                     {"pause_at", pause_at},
                     {"executed", ep0.pause_check_executed},
                     {"paused_advance_ticks_executed", ep0.paused_advance_ticks},
                     {"passed", ep0.pause_check_passed},
             }},
            {"controls",
             gobot::Json{
                     {"provided", !controls_path.empty()},
                     {"allow_truncated", allow_truncated_controls},
                     {"total_actions", total_control_actions},
                     {"executed_actions", ep0.executed_control_actions},
                     {"unexecuted_actions", unexecuted_control_actions},
             }},
            {"reset_check", reset_check_json},
            {"initial_observation", gobot::SceneBundleRuntime::ToJson(ep0.initial_observation)},
            {"final_observation", gobot::SceneBundleRuntime::ToJson(ep0.final_observation)},
    };

    if (include_generalized_state) {
        full_report["initial_generalized_state"] =
                gobot::SceneBundleRuntime::ToJson(ep0.initial_generalized_state);
        full_report["final_generalized_state"] =
                gobot::SceneBundleRuntime::ToJson(ep0.final_generalized_state);
    }

    if (record_trajectory) {
        gobot::Json traj = gobot::Json::array();
        for (std::size_t i = 0; i < ep0.trajectory.size(); ++i) {
            gobot::Json entry = gobot::SceneBundleRuntime::ToJson(ep0.trajectory[i]);
            if (include_generalized_state && i < ep0.trajectory_generalized.size()) {
                entry["generalized_state"] =
                        gobot::SceneBundleRuntime::ToJson(ep0.trajectory_generalized[i]);
            }
            traj.push_back(std::move(entry));
        }
        full_report["trajectory_count"] = traj.size();
        full_report["trajectory"] = std::move(traj);
    }

    if (!json_out_path.empty()) {
        full_report["json_out"] = json_out_path;
        std::string io_err;
        if (!WriteTextFileAtomic(json_out_path, full_report.dump(2) + "\n", &io_err)) {
            std::cerr << "Error [io_error]: " << io_err << std::endl;
            return static_cast<int>(BundleRunExitCode::Error);
        }
        gobot::Json stdout_report = full_report;
        stdout_report.erase("trajectory");
        std::cout << stdout_report.dump(2) << std::endl;
    } else {
        std::cout << full_report.dump(2) << std::endl;
    }

    if (!determinism_ok) {
        std::cerr << "Error [determinism_check_failed]: " << determinism_error << std::endl;
        return static_cast<int>(BundleRunExitCode::DeterminismCheckFailed);
    }
    return static_cast<int>(BundleRunExitCode::Ok);
}

} // namespace

int main(int argc, char** argv) {
    ConfigureDiagnosticsToStderrBeforeInit();

    if (argc < 2) {
        PrintTopLevelHelp(std::cerr);
        return static_cast<int>(BundleRunExitCode::InvalidArguments);
    }

    const std::string_view cmd(argv[1]);
    if (cmd == "-h" || cmd == "--help") {
        PrintTopLevelHelp(std::cout);
        return static_cast<int>(BundleRunExitCode::Ok);
    }

    if (cmd == "info" || cmd == "verify" || cmd == "run") {
        std::vector<char*> sub_argv;
        sub_argv.reserve(static_cast<std::size_t>(argc - 1));
        sub_argv.push_back(argv[0]);
        for (int i = 2; i < argc; ++i) {
            sub_argv.push_back(argv[i]);
        }
        const int sub_argc = static_cast<int>(sub_argv.size());
        if (cmd == "info") return RunInfoCommand(sub_argc, sub_argv.data());
        if (cmd == "verify") return RunVerifyCommand(sub_argc, sub_argv.data());
        if (cmd == "run") return RunRunCommand(sub_argc, sub_argv.data());
    }

    std::cerr << "Error: unknown subcommand '" << cmd << "'.\n\n";
    PrintTopLevelHelp(std::cerr);
    return static_cast<int>(BundleRunExitCode::InvalidArguments);
}
