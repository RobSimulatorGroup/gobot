/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/trajectory_json_io.hpp"

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace gobot {

namespace {

constexpr int kTrajectorySchemaVersion = 1;
constexpr const char* kTrajectoryFormat = "gobot.trajectory";

bool SetError(std::string* out_error, std::string message) {
    if (out_error != nullptr) {
        *out_error = std::move(message);
    }
    return false;
}

bool IsFiniteJsonNumber(const Json& v, double* out) {
    if (v.is_boolean() || !v.is_number()) {
        return false;
    }
    const double d = v.get<double>();
    if (!std::isfinite(d)) {
        return false;
    }
    if (out != nullptr) {
        *out = d;
    }
    return true;
}

bool IsExactJsonInt(const Json& v, int* out) {
    if (v.is_boolean() || !v.is_number_integer()) {
        return false;
    }
    const auto iv = v.get<std::int64_t>();
    if (out != nullptr) {
        *out = static_cast<int>(iv);
    }
    return true;
}

#if defined(GOBOT_HAS_PLANNING)

bool ParseMatrix2D(const Json& root,
                   const char* field_name,
                   int expected_rows,
                   int expected_cols,
                   planning::RowMatrixXd* out_mat,
                   std::string* out_error) {
    if (!root.contains(field_name) || !root[field_name].is_array()) {
        return SetError(out_error, std::string("Missing or invalid array field '") + field_name + "'.");
    }
    const Json& arr = root[field_name];
    if (static_cast<int>(arr.size()) != expected_rows) {
        return SetError(out_error,
                        std::string("Field '") + field_name + "' row count (" +
                                std::to_string(arr.size()) + ") does not match times length (" +
                                std::to_string(expected_rows) + ").");
    }
    planning::RowMatrixXd mat(expected_rows, expected_cols);
    for (int r = 0; r < expected_rows; ++r) {
        const Json& row = arr[static_cast<std::size_t>(r)];
        if (!row.is_array() || static_cast<int>(row.size()) != expected_cols) {
            return SetError(out_error,
                            std::string("Field '") + field_name + "' row " + std::to_string(r) +
                                    " must be an array of length " + std::to_string(expected_cols) + ".");
        }
        for (int c = 0; c < expected_cols; ++c) {
            double val = 0.0;
            if (!IsFiniteJsonNumber(row[static_cast<std::size_t>(c)], &val)) {
                return SetError(out_error,
                                std::string("Field '") + field_name + "' contains non-numeric or non-finite value at (" +
                                        std::to_string(r) + ", " + std::to_string(c) + ").");
            }
            mat(r, c) = val;
        }
    }
    *out_mat = std::move(mat);
    return true;
}

Json SerializeMatrix2D(const planning::RowMatrixXd& mat) {
    Json outer = Json::array();
    const int R = static_cast<int>(mat.rows());
    const int C = static_cast<int>(mat.cols());
    for (int r = 0; r < R; ++r) {
        Json row = Json::array();
        for (int c = 0; c < C; ++c) {
            row.push_back(mat(r, c));
        }
        outer.push_back(std::move(row));
    }
    return outer;
}

#endif

} // namespace

std::string ResolveTrajectoryIoPath(const std::string& path) {
    if (path.rfind("res://", 0) == 0 && ProjectSettings::GetInstance() != nullptr) {
        return ProjectSettings::GetInstance()->GlobalizePath(path);
    }
    return path;
}

#if defined(GOBOT_HAS_PLANNING)

bool SerializeTrajectoryToJsonString(
        const planning::TrajectoryNative& trajectory,
        const std::string& robot_name,
        const std::vector<std::string>& joint_names,
        const TrajectoryJsonMetadata& metadata,
        std::string* out_json,
        std::string* out_error) {
    if (out_json == nullptr) {
        return SetError(out_error, "Output JSON string pointer is null.");
    }
    const int T = trajectory.num_waypoints();
    const int J = trajectory.num_joints();
    if (T < 2 || J <= 0) {
        return SetError(out_error, "Trajectory must have at least 2 waypoints and 1 joint.");
    }
    if (trajectory.spline_order != 3 && trajectory.spline_order != 5) {
        return SetError(out_error, "Trajectory spline_order must be 3 or 5.");
    }
    if (trajectory.times.size() != T ||
        trajectory.velocities.rows() != T || trajectory.velocities.cols() != J ||
        trajectory.accelerations.rows() != T || trajectory.accelerations.cols() != J) {
        return SetError(out_error, "Trajectory times/positions/velocities/accelerations dimensions do not match.");
    }
    if (static_cast<int>(joint_names.size()) != J) {
        return SetError(out_error, "joint_names length must match trajectory joint count.");
    }
    std::unordered_set<std::string> seen_names;
    seen_names.reserve(joint_names.size());
    for (const std::string& jn : joint_names) {
        if (jn.empty()) {
            return SetError(out_error, "joint_names must not contain empty strings.");
        }
        if (!seen_names.insert(jn).second) {
            return SetError(out_error, "joint_names contains duplicate entry '" + jn + "'.");
        }
    }
    if (!trajectory.times.allFinite() || !trajectory.positions.allFinite() ||
        !trajectory.velocities.allFinite() || !trajectory.accelerations.allFinite()) {
        return SetError(out_error, "Trajectory contains non-finite values.");
    }
    for (int k = 0; k + 1 < T; ++k) {
        if (!(trajectory.times(k + 1) > trajectory.times(k))) {
            return SetError(out_error,
                            "Trajectory timestamps must be strictly increasing (segment " +
                                    std::to_string(k) + ").");
        }
    }
    if (trajectory.has_dt && (!std::isfinite(trajectory.dt) || trajectory.dt <= 0.0)) {
        return SetError(out_error, "Trajectory dt must be finite and positive when specified.");
    }

    Json doc = Json::object();
    doc["schema_version"] = kTrajectorySchemaVersion;
    doc["format"] = kTrajectoryFormat;
    doc["robot_name"] = robot_name;
    doc["joint_names"] = joint_names;
    doc["spline_order"] = trajectory.spline_order;
    if (trajectory.has_dt) {
        doc["dt"] = trajectory.dt;
    } else {
        doc["dt"] = nullptr;
    }

    Json times_arr = Json::array();
    for (int k = 0; k < T; ++k) {
        times_arr.push_back(trajectory.times(k));
    }
    doc["times"] = std::move(times_arr);
    doc["positions"] = SerializeMatrix2D(trajectory.positions);
    doc["velocities"] = SerializeMatrix2D(trajectory.velocities);
    doc["accelerations"] = SerializeMatrix2D(trajectory.accelerations);

    Json meta = Json::object();
    if (!metadata.retimer.empty()) meta["retimer"] = metadata.retimer;
    if (!metadata.retimer_solve_path.empty()) meta["retimer_solve_path"] = metadata.retimer_solve_path;
    if (!metadata.seed_strategy.empty()) meta["seed_strategy"] = metadata.seed_strategy;
    meta["strict_ccd"] = metadata.strict_ccd;
    if (metadata.has_margin && std::isfinite(metadata.margin)) meta["margin"] = metadata.margin;
    if (metadata.has_world_margin && std::isfinite(metadata.world_margin)) meta["world_margin"] = metadata.world_margin;
    if (metadata.has_velocity_scale && std::isfinite(metadata.velocity_scale)) {
        meta["velocity_scale"] = metadata.velocity_scale;
    }
    if (metadata.has_acceleration_scale && std::isfinite(metadata.acceleration_scale)) {
        meta["acceleration_scale"] = metadata.acceleration_scale;
    }
    if (metadata.has_jerk_scale && std::isfinite(metadata.jerk_scale)) {
        meta["jerk_scale"] = metadata.jerk_scale;
    }
    if (metadata.has_stop_at_endpoints) meta["stop_at_endpoints"] = metadata.stop_at_endpoints;
    if (!metadata.active_joints.empty()) meta["active_joints"] = metadata.active_joints;
    doc["metadata"] = std::move(meta);

    *out_json = doc.dump(2);
    return true;
}

bool ParseTrajectoryFromJsonString(
        const std::string& json_text,
        ImportedTrajectoryDocument* out_doc,
        std::string* out_error) {
    if (out_doc == nullptr) {
        return SetError(out_error, "Output document pointer is null.");
    }
    Json root;
    try {
        root = Json::parse(json_text);
    } catch (const std::exception& ex) {
        return SetError(out_error, std::string("Invalid JSON syntax: ") + ex.what());
    }
    if (!root.is_object()) {
        return SetError(out_error, "Trajectory JSON root must be an object.");
    }

    int schema_ver = 0;
    if (!root.contains("schema_version") || !IsExactJsonInt(root["schema_version"], &schema_ver) ||
        schema_ver != kTrajectorySchemaVersion) {
        return SetError(out_error, "Unsupported or missing schema_version (expected integer 1).");
    }
    if (!root.contains("format") || !root["format"].is_string() ||
        root["format"].get<std::string>() != kTrajectoryFormat) {
        return SetError(out_error, "Unsupported or missing format (expected 'gobot.trajectory').");
    }
    if (!root.contains("robot_name") || !root["robot_name"].is_string()) {
        return SetError(out_error, "Missing or invalid string field 'robot_name'.");
    }

    if (!root.contains("joint_names") || !root["joint_names"].is_array() || root["joint_names"].empty()) {
        return SetError(out_error, "Missing or empty array field 'joint_names'.");
    }
    std::vector<std::string> joint_names;
    joint_names.reserve(root["joint_names"].size());
    std::unordered_set<std::string> seen_joints;
    for (std::size_t i = 0; i < root["joint_names"].size(); ++i) {
        const Json& jv = root["joint_names"][i];
        if (!jv.is_string()) {
            return SetError(out_error, "joint_names[" + std::to_string(i) + "] must be a string.");
        }
        const std::string jn = jv.get<std::string>();
        if (jn.empty()) {
            return SetError(out_error, "joint_names[" + std::to_string(i) + "] must not be empty.");
        }
        if (!seen_joints.insert(jn).second) {
            return SetError(out_error, "joint_names contains duplicate entry '" + jn + "'.");
        }
        joint_names.push_back(jn);
    }
    const int J = static_cast<int>(joint_names.size());

    int spline_order = 0;
    if (!root.contains("spline_order") || !IsExactJsonInt(root["spline_order"], &spline_order) ||
        (spline_order != 3 && spline_order != 5)) {
        return SetError(out_error, "Field 'spline_order' must be integer 3 or 5.");
    }

    bool has_dt = false;
    double dt = 0.0;
    if (!root.contains("dt")) {
        return SetError(out_error, "Missing required field 'dt' (number or null).");
    }
    if (!root["dt"].is_null()) {
        if (!IsFiniteJsonNumber(root["dt"], &dt) || dt <= 0.0) {
            return SetError(out_error, "Field 'dt' must be null or a finite positive number.");
        }
        has_dt = true;
    }

    if (!root.contains("times") || !root["times"].is_array()) {
        return SetError(out_error, "Missing or invalid array field 'times'.");
    }
    const Json& times_json = root["times"];
    const int T = static_cast<int>(times_json.size());
    if (T < 2) {
        return SetError(out_error, "Field 'times' must contain at least 2 timestamps.");
    }
    Eigen::VectorXd times(T);
    for (int k = 0; k < T; ++k) {
        double tk = 0.0;
        if (!IsFiniteJsonNumber(times_json[static_cast<std::size_t>(k)], &tk)) {
            return SetError(out_error, "Field 'times' contains non-numeric or non-finite entry at index " +
                                               std::to_string(k) + ".");
        }
        if (k > 0 && !(tk > times(k - 1))) {
            return SetError(out_error,
                            "Field 'times' must be strictly increasing (segment " +
                                    std::to_string(k - 1) + ").");
        }
        times(k) = tk;
    }

    planning::TrajectoryNative traj;
    traj.times = std::move(times);
    traj.spline_order = spline_order;
    traj.has_dt = has_dt;
    traj.dt = dt;

    if (!ParseMatrix2D(root, "positions", T, J, &traj.positions, out_error) ||
        !ParseMatrix2D(root, "velocities", T, J, &traj.velocities, out_error) ||
        !ParseMatrix2D(root, "accelerations", T, J, &traj.accelerations, out_error)) {
        return false;
    }

    TrajectoryJsonMetadata meta;
    if (root.contains("metadata") && !root["metadata"].is_null()) {
        if (!root["metadata"].is_object()) {
            return SetError(out_error, "Field 'metadata' must be a JSON object or null.");
        }
        const Json& m = root["metadata"];
        if (m.contains("retimer") && m["retimer"].is_string()) {
            meta.retimer = m["retimer"].get<std::string>();
        }
        if (m.contains("retimer_solve_path") && m["retimer_solve_path"].is_string()) {
            meta.retimer_solve_path = m["retimer_solve_path"].get<std::string>();
        }
        if (m.contains("seed_strategy") && m["seed_strategy"].is_string()) {
            meta.seed_strategy = m["seed_strategy"].get<std::string>();
        }
        if (m.contains("strict_ccd") && m["strict_ccd"].is_boolean()) {
            meta.strict_ccd = m["strict_ccd"].get<bool>();
        }
        if (m.contains("margin") && IsFiniteJsonNumber(m["margin"], &meta.margin)) {
            meta.has_margin = true;
        }
        if (m.contains("world_margin") && IsFiniteJsonNumber(m["world_margin"], &meta.world_margin)) {
            meta.has_world_margin = true;
        }
        if (m.contains("velocity_scale") && IsFiniteJsonNumber(m["velocity_scale"], &meta.velocity_scale)) {
            meta.has_velocity_scale = true;
        }
        if (m.contains("acceleration_scale") && IsFiniteJsonNumber(m["acceleration_scale"], &meta.acceleration_scale)) {
            meta.has_acceleration_scale = true;
        }
        if (m.contains("jerk_scale") && IsFiniteJsonNumber(m["jerk_scale"], &meta.jerk_scale)) {
            meta.has_jerk_scale = true;
        }
        if (m.contains("stop_at_endpoints") && m["stop_at_endpoints"].is_boolean()) {
            meta.has_stop_at_endpoints = true;
            meta.stop_at_endpoints = m["stop_at_endpoints"].get<bool>();
        }
        if (m.contains("active_joints") && m["active_joints"].is_array()) {
            for (const Json& aj : m["active_joints"]) {
                if (aj.is_string() && !aj.get<std::string>().empty()) {
                    meta.active_joints.push_back(aj.get<std::string>());
                }
            }
        }
    }

    ImportedTrajectoryDocument doc;
    doc.robot_name = root["robot_name"].get<std::string>();
    doc.joint_names = std::move(joint_names);
    doc.trajectory = std::move(traj);
    doc.metadata = std::move(meta);
    *out_doc = std::move(doc);
    return true;
}

bool WriteTrajectoryJsonFile(
        const std::string& path,
        const planning::TrajectoryNative& trajectory,
        const std::string& robot_name,
        const std::vector<std::string>& joint_names,
        const TrajectoryJsonMetadata& metadata,
        std::string* out_error) {
    if (path.empty()) {
        return SetError(out_error, "Export trajectory path is empty.");
    }
    std::string json_text;
    if (!SerializeTrajectoryToJsonString(trajectory, robot_name, joint_names, metadata, &json_text, out_error)) {
        return false;
    }
    const std::filesystem::path fs_path(ResolveTrajectoryIoPath(path));
    try {
        if (fs_path.has_parent_path() && !fs_path.parent_path().empty()) {
            std::filesystem::create_directories(fs_path.parent_path());
        }
        std::ofstream ofs(fs_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return SetError(out_error, "Failed to open trajectory file for writing: " + fs_path.string());
        }
        ofs.write(json_text.data(), static_cast<std::streamsize>(json_text.size()));
        ofs.put('\n');
        ofs.flush();
        if (!ofs.good()) {
            return SetError(out_error, "Failed while writing trajectory file: " + fs_path.string());
        }
    } catch (const std::exception& ex) {
        return SetError(out_error, std::string("Failed writing trajectory file: ") + ex.what());
    }
    return true;
}

bool ReadTrajectoryJsonFile(
        const std::string& path,
        ImportedTrajectoryDocument* out_doc,
        std::string* out_error) {
    if (path.empty()) {
        return SetError(out_error, "Import trajectory path is empty.");
    }
    const std::filesystem::path fs_path(ResolveTrajectoryIoPath(path));
    std::ifstream ifs(fs_path, std::ios::binary);
    if (!ifs.is_open()) {
        return SetError(out_error, "Failed to open trajectory file: " + fs_path.string());
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (ifs.bad()) {
        return SetError(out_error, "Failed reading trajectory file: " + fs_path.string());
    }
    return ParseTrajectoryFromJsonString(oss.str(), out_doc, out_error);
}

bool RemapTrajectoryJointsToRobot(
        const ImportedTrajectoryDocument& doc,
        const std::string& target_robot_name,
        const std::vector<std::string>& target_short_joint_names,
        const std::vector<std::string>& target_canonical_joint_names,
        planning::TrajectoryNative* out_reordered,
        std::string* out_error) {
    if (out_reordered == nullptr) {
        return SetError(out_error, "Output trajectory pointer is null.");
    }
    const std::size_t J = target_short_joint_names.size();
    if (J == 0 || target_canonical_joint_names.size() != J) {
        return SetError(out_error, "Target robot has invalid joint metadata.");
    }
    if (doc.joint_names.empty() || static_cast<std::size_t>(doc.trajectory.num_joints()) != doc.joint_names.size()) {
        return SetError(out_error, "Trajectory joint_names does not match trajectory column count.");
    }

    std::unordered_map<std::string, std::size_t> canon_to_dst;
    std::unordered_map<std::string, std::size_t> short_to_dst;
    std::unordered_set<std::string> ambiguous_short;
    canon_to_dst.reserve(J);
    short_to_dst.reserve(J);
    for (std::size_t i = 0; i < J; ++i) {
        canon_to_dst[target_canonical_joint_names[i]] = i;
        if (!short_to_dst.emplace(target_short_joint_names[i], i).second) {
            ambiguous_short.insert(target_short_joint_names[i]);
        }
    }

    std::unordered_set<std::string> seen_input;
    std::vector<int> dst_to_src(J, -1);
    for (std::size_t src = 0; src < doc.joint_names.size(); ++src) {
        const std::string& name = doc.joint_names[src];
        if (name.empty()) {
            return SetError(out_error, "Imported trajectory contains an empty joint name.");
        }
        if (!seen_input.insert(name).second) {
            return SetError(out_error, "Imported trajectory contains duplicate joint name '" + name + "'.");
        }
        std::size_t dst = 0;
        if (name.find("::") != std::string::npos) {
            auto it = canon_to_dst.find(name);
            if (it == canon_to_dst.end()) {
                return SetError(out_error,
                                "Imported trajectory joint '" + name + "' does not exist on robot '" +
                                        target_robot_name + "'.");
            }
            dst = it->second;
        } else {
            if (ambiguous_short.count(name) > 0) {
                return SetError(out_error,
                                "Unqualified joint name '" + name + "' is ambiguous on target robot.");
            }
            auto it = short_to_dst.find(name);
            if (it == short_to_dst.end()) {
                return SetError(out_error,
                                "Imported trajectory joint '" + name + "' does not exist on robot '" +
                                        target_robot_name + "'.");
            }
            dst = it->second;
        }
        if (dst_to_src[dst] != -1) {
            return SetError(out_error,
                            "Imported trajectory maps multiple columns to joint '" +
                                    target_short_joint_names[dst] + "'.");
        }
        dst_to_src[dst] = static_cast<int>(src);
    }

    for (std::size_t dst = 0; dst < J; ++dst) {
        if (dst_to_src[dst] < 0) {
            return SetError(out_error,
                            "Imported trajectory is missing required joint '" +
                                    target_short_joint_names[dst] + "' of robot '" + target_robot_name + "'.");
        }
    }

    const int T = doc.trajectory.num_waypoints();
    planning::TrajectoryNative reordered;
    reordered.times = doc.trajectory.times;
    reordered.spline_order = doc.trajectory.spline_order;
    reordered.has_dt = doc.trajectory.has_dt;
    reordered.dt = doc.trajectory.dt;
    reordered.positions.resize(T, static_cast<Eigen::Index>(J));
    reordered.velocities.resize(T, static_cast<Eigen::Index>(J));
    reordered.accelerations.resize(T, static_cast<Eigen::Index>(J));
    for (std::size_t dst = 0; dst < J; ++dst) {
        const Eigen::Index src_col = static_cast<Eigen::Index>(dst_to_src[dst]);
        const Eigen::Index dst_col = static_cast<Eigen::Index>(dst);
        reordered.positions.col(dst_col) = doc.trajectory.positions.col(src_col);
        reordered.velocities.col(dst_col) = doc.trajectory.velocities.col(src_col);
        reordered.accelerations.col(dst_col) = doc.trajectory.accelerations.col(src_col);
    }
    *out_reordered = std::move(reordered);
    return true;
}

TrajectoryExecutionEligibility EvaluateTrajectoryExecutionEligibility(
        const planning::WorldSnapshot& snapshot,
        const planning::TrajectoryNative& trajectory,
        const planning::SolverConfigNative& solver_cfg,
        const std::vector<std::uint8_t>& active_mask,
        bool snapshot_matches,
        bool joint_mapping_ok,
        const Eigen::VectorXd* expected_locked_q) {
    TrajectoryExecutionEligibility out;
    out.snapshot_matches = snapshot_matches;
    out.joint_mapping_ok = joint_mapping_ok;
    out.strict_ccd_status = solver_cfg.strict_ccd ? StrictCCDStatus::NotRun : StrictCCDStatus::Disabled;

    auto set_first_reason = [&](const std::string& r) {
        if (out.reason.empty()) {
            out.reason = r;
        }
    };

    const int T = trajectory.num_waypoints();
    const int J = snapshot.kin.num_joints();
    if (T < 2 || J <= 0 || trajectory.num_joints() != J || trajectory.times.size() != T ||
        trajectory.velocities.rows() != T || trajectory.velocities.cols() != J ||
        trajectory.accelerations.rows() != T || trajectory.accelerations.cols() != J) {
        out.reason = "Trajectory has invalid waypoint or joint dimensions.";
        return out;
    }
    if (trajectory.spline_order != 3 && trajectory.spline_order != 5) {
        out.reason = "Trajectory spline_order must be 3 or 5.";
        return out;
    }
    if (!trajectory.times.allFinite() || !trajectory.positions.allFinite() ||
        !trajectory.velocities.allFinite() || !trajectory.accelerations.allFinite()) {
        out.reason = "Trajectory contains non-finite values.";
        return out;
    }

    bool strictly_increasing = true;
    for (int k = 0; k + 1 < T; ++k) {
        if (!(trajectory.times(k + 1) > trajectory.times(k))) {
            strictly_increasing = false;
            set_first_reason("Trajectory timestamps must be strictly increasing (segment " +
                             std::to_string(k) + ").");
            break;
        }
    }
    if (!strictly_increasing) {
        return out;
    }

    // Structurally valid and inspectable on the timeline.
    out.valid = true;

    // Gate 2: Time origin |times[0]| <= 1e-9 (monotonicity & finiteness verified above).
    if (std::abs(trajectory.times(0)) <= 1e-9) {
        out.timing_valid = true;
    } else {
        out.timing_valid = false;
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "Trajectory must start at t = 0 (found times[0] = %.6g s).",
                      trajectory.times(0));
        set_first_reason(buf);
    }

    // Gate 3: Joint mapping flag.
    if (!joint_mapping_ok) {
        set_first_reason("Trajectory joint mapping does not match the current robot.");
    }

    // Gate 4: Inactive/locked joint invariance.
    out.inactive_joints_locked = true;
    if (static_cast<int>(active_mask.size()) == J) {
        constexpr double kLockedTol = 1e-6;
        for (int j = 0; j < J; ++j) {
            if (active_mask[static_cast<std::size_t>(j)] != 0) {
                continue;
            }
            const double ref_q = (expected_locked_q != nullptr && expected_locked_q->size() == J)
                    ? (*expected_locked_q)(j)
                    : trajectory.positions(0, j);
            const double pos_err = (trajectory.positions.col(j).array() - ref_q).abs().maxCoeff();
            const double vel_err = trajectory.velocities.col(j).lpNorm<Eigen::Infinity>();
            const double acc_err = (trajectory.spline_order == 5)
                    ? trajectory.accelerations.col(j).lpNorm<Eigen::Infinity>()
                    : 0.0;
            if (pos_err > kLockedTol || vel_err > kLockedTol || acc_err > kLockedTol) {
                out.inactive_joints_locked = false;
                const std::string jlabel = (static_cast<std::size_t>(j) < snapshot.kin.joint_names().size())
                        ? snapshot.kin.joint_names()[static_cast<std::size_t>(j)]
                        : ("joint_" + std::to_string(j));
                char buf[220];
                std::snprintf(buf, sizeof(buf),
                              "Inactive/locked joint '%s' drifts along trajectory (pos=%.2e, vel=%.2e, acc=%.2e).",
                              jlabel.c_str(), pos_err, vel_err, acc_err);
                set_first_reason(buf);
                break;
            }
        }
    }

    // Gate 5: Stationary start (Phase B execution gate; moving-start trajectories remain inspectable).
    constexpr double kEndpointRestTol = 1e-4;
    {
        const double v0 = trajectory.velocities.row(0).lpNorm<Eigen::Infinity>();
        const double a0 = (trajectory.spline_order == 5)
                ? trajectory.accelerations.row(0).lpNorm<Eigen::Infinity>()
                : 0.0;
        out.stationary_start = (v0 <= kEndpointRestTol) && (a0 <= kEndpointRestTol);
        if (!out.stationary_start) {
            char buf[220];
            std::snprintf(buf, sizeof(buf),
                          "Moving-start trajectory (max |v(0)|=%.2e, |a(0)|=%.2e) can be inspected on the timeline "
                          "but cannot be directly executed in MuJoCo.",
                          v0, a0);
            set_first_reason(buf);
        }
    }

    // Gate 6: Stationary goal (required for HoldingGoal handoff).
    {
        const double vT = trajectory.velocities.row(T - 1).lpNorm<Eigen::Infinity>();
        const double aT = (trajectory.spline_order == 5)
                ? trajectory.accelerations.row(T - 1).lpNorm<Eigen::Infinity>()
                : 0.0;
        out.stationary_goal = (vT <= kEndpointRestTol) && (aT <= kEndpointRestTol);
        if (!out.stationary_goal) {
            char buf[220];
            std::snprintf(buf, sizeof(buf),
                          "Non-stationary goal (max |v(T)|=%.2e, |a(T)|=%.2e) fails HoldingGoal rest requirement.",
                          vT, aT);
            set_first_reason(buf);
        }
    }

    // Gate 1: Full continuous dynamics bounds, joint limits, collision, and strict CCD on current snapshot.
    try {
        planning::SolverConfigNative eff_cfg = solver_cfg;
        eff_cfg.spline_order = trajectory.spline_order;
        const planning::TrajectoryValidationNative vres = planning::validate_trajectory_on_snapshot(
                snapshot, trajectory, eff_cfg, nullptr, nullptr, /*check_bounds=*/true);
        if (vres.strict_ccd == planning::StrictCCDResult::Passed) {
            out.strict_ccd_status = StrictCCDStatus::Passed;
        } else if (vres.strict_ccd == planning::StrictCCDResult::Failed) {
            out.strict_ccd_status = StrictCCDStatus::Failed;
        }
        out.dynamics_and_collision_ok = vres.ok;
        if (!vres.ok) {
            set_first_reason(vres.reason.empty()
                                     ? "Trajectory failed dynamics or collision certification on current scene."
                                     : vres.reason);
        }
    } catch (const std::exception& ex) {
        out.dynamics_and_collision_ok = false;
        set_first_reason(std::string("Trajectory certification failed: ") + ex.what());
    }

    if (!snapshot_matches) {
        set_first_reason("Scene or parameters changed; Re-Plan or re-certify required before execution.");
    }

    out.executable_in_mujoco = out.valid &&
                               out.snapshot_matches &&
                               out.joint_mapping_ok &&
                               out.timing_valid &&
                               out.dynamics_and_collision_ok &&
                               out.inactive_joints_locked &&
                               out.stationary_start &&
                               out.stationary_goal;
    if (out.executable_in_mujoco) {
        out.reason.clear();
    }
    return out;
}

#endif

} // namespace gobot
