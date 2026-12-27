/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/imgui/motion_planning_panel.hpp"

#include "gobot/core/registration.hpp"
#include "gobot/editor/editor.hpp"
#include "gobot/editor/ik_ghost_session.hpp"
#include "gobot/editor/motion_planning_session.hpp"
#include "gobot/editor/planning_scene_bridge.hpp"
#include "gobot/editor/trajectory_execution_session.hpp"
#include "gobot/physics/physics_server.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/simulation/simulation_server.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace gobot {

namespace {

void CollectRobotsRecursive(Node* node, std::vector<Robot3D*>& out) {
    if (node == nullptr) {
        return;
    }
    if (auto* robot = Object::PointerCastTo<Robot3D>(node);
        robot != nullptr && !robot->IsMountedSubRobot()) {
        out.push_back(robot);
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        CollectRobotsRecursive(node->GetChild(static_cast<int>(i)), out);
    }
}

const char* StatusLabel(MotionPlanningStatus status) {
    switch (status) {
        case MotionPlanningStatus::Idle: return "Idle";
        case MotionPlanningStatus::Planning: return "Planning...";
        case MotionPlanningStatus::Ready: return "Ready";
        case MotionPlanningStatus::Stale: return "Stale";
        case MotionPlanningStatus::Cancelled: return "Cancelled";
        case MotionPlanningStatus::TimedOut: return "Timed Out";
        case MotionPlanningStatus::Failed: return "Failed";
        case MotionPlanningStatus::SyncError: return "Sync Error";
        case MotionPlanningStatus::Unavailable: return "Unavailable";
    }
    return "Unknown";
}

ImVec4 StatusColor(MotionPlanningStatus status) {
    switch (status) {
        case MotionPlanningStatus::Ready: return ImVec4(0.22f, 0.88f, 0.44f, 1.0f);
        case MotionPlanningStatus::Planning: return ImVec4(0.32f, 0.72f, 0.98f, 1.0f);
        case MotionPlanningStatus::Stale: return ImVec4(0.98f, 0.62f, 0.16f, 1.0f);
        case MotionPlanningStatus::Cancelled: return ImVec4(0.76f, 0.76f, 0.76f, 1.0f);
        case MotionPlanningStatus::TimedOut:
        case MotionPlanningStatus::Failed:
        case MotionPlanningStatus::SyncError: return ImVec4(0.95f, 0.30f, 0.30f, 1.0f);
        case MotionPlanningStatus::Idle:
        case MotionPlanningStatus::Unavailable:
        default: return ImVec4(0.70f, 0.74f, 0.80f, 1.0f);
    }
}

const char* StrictCCDLabel(StrictCCDStatus status) {
    switch (status) {
        case StrictCCDStatus::NotRun: return "Not run";
        case StrictCCDStatus::Passed: return "Passed";
        case StrictCCDStatus::Failed: return "Failed";
        case StrictCCDStatus::Disabled:
        default: return "Disabled";
    }
}

ImVec4 StrictCCDColor(StrictCCDStatus status) {
    switch (status) {
        case StrictCCDStatus::Passed: return ImVec4(0.22f, 0.88f, 0.44f, 1.0f);
        case StrictCCDStatus::Failed: return ImVec4(0.95f, 0.30f, 0.30f, 1.0f);
        case StrictCCDStatus::Disabled:
        default: return ImVec4(0.70f, 0.74f, 0.80f, 1.0f);
    }
}

ImU32 JointCurveColor(int joint_idx) {
    static constexpr ImU32 kPalette[] = {
            IM_COL32(76, 201, 240, 235),
            IM_COL32(247, 157, 101, 235),
            IM_COL32(128, 237, 153, 235),
            IM_COL32(242, 132, 130, 235),
            IM_COL32(199, 125, 255, 235),
            IM_COL32(255, 209, 102, 235),
            IM_COL32(114, 239, 221, 235),
            IM_COL32(255, 117, 143, 235),
    };
    const int n = static_cast<int>(sizeof(kPalette) / sizeof(kPalette[0]));
    return kPalette[(joint_idx >= 0 ? joint_idx : 0) % n];
}

void DrawDashedHLine(ImDrawList* dl, float x0, float x1, float y, ImU32 col, float thickness = 1.0f) {
    constexpr float kDash = 5.0f;
    constexpr float kGap = 4.0f;
    for (float x = x0; x < x1; x += kDash + kGap) {
        dl->AddLine(ImVec2(x, y), ImVec2(std::min(x + kDash, x1), y), col, thickness);
    }
}

void DrawTimelineScrubber(MotionPlanningSession* session,
                          const TrajectoryProfileCache& profile,
                          const TrajectoryDebugOverlayData& dbg) {
    const double duration = session->GetTrajectoryDuration();
    const TrajectoryTimelineState& tl = session->GetTimelineState();
    const float avail_w = std::max(120.0f, ImGui::GetContentRegionAvail().x);
    constexpr float kHeight = 28.0f;

    const ImVec2 p0 = ImGui::GetCursorScreenPos();
    const ImVec2 p1(p0.x + avail_w, p0.y + kHeight);
    ImGui::InvisibleButton("##mp_timeline_scrubber", ImVec2(avail_w, kHeight));

    const bool hovered = ImGui::IsItemHovered();
    const bool active = ImGui::IsItemActive();
    const float pad_x = 6.0f;
    const float track_x0 = p0.x + pad_x;
    const float track_x1 = std::max(track_x0 + 1.0f, p1.x - pad_x);
    const float track_w = track_x1 - track_x0;

    auto frac_from_mouse = [&]() -> double {
        const float mx = ImGui::GetIO().MousePos.x;
        return std::clamp(static_cast<double>((mx - track_x0) / track_w), 0.0, 1.0);
    };
    if (active && duration > 0.0) {
        session->SeekPreviewTime(frac_from_mouse() * duration);
    }

    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p0, p1, IM_COL32(28, 32, 40, 230), 4.0f);
    dl->AddRect(p0, p1, IM_COL32(72, 82, 98, 220), 4.0f);

    const float mid_y = 0.5f * (p0.y + p1.y);
    dl->AddLine(ImVec2(track_x0, mid_y), ImVec2(track_x1, mid_y), IM_COL32(95, 105, 122, 200), 2.0f);

    const double t0 = profile.waypoint_times.empty() ? 0.0 : profile.waypoint_times.front();
    if (duration > 1e-9) {
        // Progress fill
        const float cur_frac = static_cast<float>(std::clamp(tl.current_time_s / duration, 0.0, 1.0));
        const float cur_x = track_x0 + cur_frac * track_w;
        dl->AddLine(ImVec2(track_x0, mid_y), ImVec2(cur_x, mid_y), IM_COL32(42, 200, 245, 220), 3.0f);

        // Waypoint ticks
        const std::size_t num_wp = profile.waypoint_times.size();
        const std::size_t wp_stride = (num_wp > 120) ? std::max<std::size_t>(1, num_wp / 120) : 1;
        for (std::size_t k = 0; k < num_wp; k += wp_stride) {
            const float wf = static_cast<float>(std::clamp((profile.waypoint_times[k] - t0) / duration, 0.0, 1.0));
            const float wx = track_x0 + wf * track_w;
            dl->AddLine(ImVec2(wx, p0.y + 5.0f), ImVec2(wx, p1.y - 5.0f), IM_COL32(150, 160, 178, 130), 1.0f);
        }

        // Worst sampled clearance marker
        if (dbg.has_sampled_clearance) {
            const float wf = static_cast<float>(std::clamp((dbg.sampled_worst_time - t0) / duration, 0.0, 1.0));
            const float wx = track_x0 + wf * track_w;
            const ImU32 wcol = (dbg.sampled_mesh_intersection || dbg.sampled_margin_violation)
                    ? IM_COL32(250, 70, 62, 245)
                    : IM_COL32(255, 204, 56, 235);
            dl->AddTriangleFilled(ImVec2(wx, p0.y + 2.0f),
                                  ImVec2(wx - 4.0f, p0.y + 8.0f),
                                  ImVec2(wx + 4.0f, p0.y + 8.0f), wcol);
            dl->AddLine(ImVec2(wx, p0.y + 8.0f), ImVec2(wx, p1.y - 3.0f), wcol, 1.5f);
        }

        // Cursor handle
        dl->AddLine(ImVec2(cur_x, p0.y + 2.0f), ImVec2(cur_x, p1.y - 2.0f), IM_COL32(240, 248, 255, 255), 2.0f);
        dl->AddCircleFilled(ImVec2(cur_x, mid_y), 5.0f, IM_COL32(42, 210, 250, 255));
        dl->AddCircle(ImVec2(cur_x, mid_y), 5.0f, IM_COL32(18, 22, 28, 255), 12, 1.5f);
    }

    if (hovered && duration > 0.0) {
        const double hover_t = frac_from_mouse() * duration;
        ImGui::SetTooltip("Scrub t = %.3f / %.3f s", hover_t, duration);
    }
}

void DrawTrajectoryCurvesPlot(MotionPlanningSession* session,
                              const TrajectoryProfileCache& profile,
                              int channel,
                              int joint_filter) {
    const bool is_clearance = (channel == 4);
    const std::vector<double>& times = is_clearance ? profile.clearance_times : profile.sample_times;
    if (times.size() < 2) {
        if (is_clearance) {
            ImGui::TextDisabled("Clearance profile computing or unavailable...");
        } else {
            ImGui::TextDisabled("No sampled curve data.");
        }
        return;
    }

    const double t_start = times.front();
    const double t_end = times.back();
    const double t_span = std::max(1e-9, t_end - t_start);

    auto get_joint_series = [&](const TrajectoryJointProfile& jp) -> const std::vector<double>& {
        switch (channel) {
            case 0: return jp.positions;
            case 1: return jp.velocities;
            case 2: return jp.accelerations;
            case 3:
            default: return jp.jerks;
        }
    };

    double y_min = std::numeric_limits<double>::infinity();
    double y_max = -std::numeric_limits<double>::infinity();
    const int J = static_cast<int>(profile.joints.size());
    const int j_begin = (joint_filter >= 0 && joint_filter < J) ? joint_filter : 0;
    const int j_end = (joint_filter >= 0 && joint_filter < J) ? (joint_filter + 1) : J;

    if (is_clearance) {
        for (double d : profile.clearance_min_distances) {
            if (std::isfinite(d)) {
                y_min = std::min(y_min, d);
                y_max = std::max(y_max, d);
            }
        }
        y_min = std::min(y_min, 0.0);
        y_max = std::max(y_max, std::max(profile.self_margin, profile.world_margin) * 1.5);
    } else {
        for (int j = j_begin; j < j_end; ++j) {
            const auto& vals = get_joint_series(profile.joints[static_cast<std::size_t>(j)]);
            for (double v : vals) {
                if (std::isfinite(v)) {
                    y_min = std::min(y_min, v);
                    y_max = std::max(y_max, v);
                }
            }
        }
        if (joint_filter >= 0 && joint_filter < J) {
            const TrajectoryJointProfile& jp = profile.joints[static_cast<std::size_t>(joint_filter)];
            if (channel == 0) {
                if (std::isfinite(jp.lower_limit)) y_min = std::min(y_min, jp.lower_limit);
                if (std::isfinite(jp.upper_limit)) y_max = std::max(y_max, jp.upper_limit);
            } else if (channel == 1 && std::isfinite(jp.velocity_limit)) {
                y_min = std::min(y_min, -jp.velocity_limit);
                y_max = std::max(y_max, jp.velocity_limit);
            } else if (channel == 2 && std::isfinite(jp.acceleration_limit)) {
                y_min = std::min(y_min, -jp.acceleration_limit);
                y_max = std::max(y_max, jp.acceleration_limit);
            } else if (channel == 3 && std::isfinite(jp.jerk_limit)) {
                y_min = std::min(y_min, -jp.jerk_limit);
                y_max = std::max(y_max, jp.jerk_limit);
            }
        }
    }

    if (!std::isfinite(y_min) || !std::isfinite(y_max)) {
        y_min = -1.0;
        y_max = 1.0;
    }
    double y_range = y_max - y_min;
    if (y_range < 1e-6) {
        y_min -= 0.5;
        y_max += 0.5;
        y_range = 1.0;
    } else {
        y_min -= 0.08 * y_range;
        y_max += 0.08 * y_range;
        y_range = y_max - y_min;
    }

    const float avail_w = std::max(140.0f, ImGui::GetContentRegionAvail().x);
    constexpr float kPlotH = 136.0f;
    const ImVec2 p0 = ImGui::GetCursorScreenPos();
    const ImVec2 p1(p0.x + avail_w, p0.y + kPlotH);
    ImGui::InvisibleButton("##mp_curves_canvas", ImVec2(avail_w, kPlotH));
    const bool hovered = ImGui::IsItemHovered();
    const bool active = ImGui::IsItemActive();

    const float pad_l = 6.0f;
    const float pad_r = 6.0f;
    const float pad_t = 14.0f;
    const float pad_b = 14.0f;
    const float plot_x0 = p0.x + pad_l;
    const float plot_x1 = std::max(plot_x0 + 1.0f, p1.x - pad_r);
    const float plot_y0 = p0.y + pad_t;
    const float plot_y1 = std::max(plot_y0 + 1.0f, p1.y - pad_b);
    const float plot_w = plot_x1 - plot_x0;
    const float plot_h = plot_y1 - plot_y0;

    auto to_x = [&](double t) -> float {
        return plot_x0 + static_cast<float>(std::clamp((t - t_start) / t_span, 0.0, 1.0)) * plot_w;
    };
    auto to_y = [&](double v) -> float {
        const double norm = std::clamp((v - y_min) / y_range, 0.0, 1.0);
        return plot_y1 - static_cast<float>(norm) * plot_h;
    };

    if (active && session->GetTrajectoryDuration() > 0.0) {
        const double frac = std::clamp(
                static_cast<double>((ImGui::GetIO().MousePos.x - plot_x0) / plot_w), 0.0, 1.0);
        session->SeekPreviewTime(frac * session->GetTrajectoryDuration());
    }

    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p0, p1, IM_COL32(22, 26, 32, 235), 4.0f);
    dl->AddRect(p0, p1, IM_COL32(66, 76, 92, 220), 4.0f);

    // Zero reference line
    if (y_min <= 0.0 && y_max >= 0.0) {
        DrawDashedHLine(dl, plot_x0, plot_x1, to_y(0.0), IM_COL32(120, 130, 145, 130), 1.0f);
    }

    // Limit / Margin reference lines
    if (is_clearance) {
        if (profile.self_margin > 0.0) {
            DrawDashedHLine(dl, plot_x0, plot_x1, to_y(profile.self_margin), IM_COL32(245, 92, 74, 200), 1.2f);
        }
        if (profile.world_margin > 0.0 && std::abs(profile.world_margin - profile.self_margin) > 1e-6) {
            DrawDashedHLine(dl, plot_x0, plot_x1, to_y(profile.world_margin), IM_COL32(250, 184, 58, 200), 1.2f);
        }
    } else if (joint_filter >= 0 && joint_filter < J) {
        const TrajectoryJointProfile& jp = profile.joints[static_cast<std::size_t>(joint_filter)];
        const ImU32 lim_col = IM_COL32(240, 86, 78, 185);
        if (channel == 0) {
            if (std::isfinite(jp.lower_limit)) DrawDashedHLine(dl, plot_x0, plot_x1, to_y(jp.lower_limit), lim_col, 1.2f);
            if (std::isfinite(jp.upper_limit)) DrawDashedHLine(dl, plot_x0, plot_x1, to_y(jp.upper_limit), lim_col, 1.2f);
        } else {
            const double lim = (channel == 1) ? jp.velocity_limit
                                              : ((channel == 2) ? jp.acceleration_limit : jp.jerk_limit);
            if (std::isfinite(lim)) {
                DrawDashedHLine(dl, plot_x0, plot_x1, to_y(lim), lim_col, 1.2f);
                DrawDashedHLine(dl, plot_x0, plot_x1, to_y(-lim), lim_col, 1.2f);
            }
        }
    }

    // Decimate visually only when sample count exceeds pixel width (always keeping endpoints).
    const std::size_t S = times.size();
    const std::size_t max_draw_pts = static_cast<std::size_t>(std::max(32.0f, plot_w));
    const std::size_t stride = (S > max_draw_pts) ? std::max<std::size_t>(1, S / max_draw_pts) : 1;

    auto draw_series = [&](const std::vector<double>& vals, ImU32 col, float thickness) {
        if (vals.size() != S) return;
        ImVec2 prev(to_x(times[0]), to_y(vals[0]));
        bool prev_ok = std::isfinite(vals[0]);
        for (std::size_t i = stride; i < S; i += stride) {
            const ImVec2 cur(to_x(times[i]), to_y(vals[i]));
            const bool cur_ok = std::isfinite(vals[i]);
            if (prev_ok && cur_ok) {
                dl->AddLine(prev, cur, col, thickness);
            }
            prev = cur;
            prev_ok = cur_ok;
        }
        if ((S - 1) % stride != 0) {
            const ImVec2 last(to_x(times[S - 1]), to_y(vals[S - 1]));
            if (prev_ok && std::isfinite(vals[S - 1])) {
                dl->AddLine(prev, last, col, thickness);
            }
        }
    };

    if (is_clearance) {
        draw_series(profile.clearance_min_distances, IM_COL32(76, 224, 168, 240), 2.0f);
        for (std::size_t i = 0; i < S; ++i) {
            const bool inter = (i < profile.clearance_mesh_intersection.size() &&
                                profile.clearance_mesh_intersection[i] != 0);
            const bool viol = (i < profile.clearance_margin_violation.size() &&
                               profile.clearance_margin_violation[i] != 0);
            if ((inter || viol) && std::isfinite(profile.clearance_min_distances[i])) {
                const float x = to_x(times[i]);
                dl->AddCircleFilled(ImVec2(x, to_y(profile.clearance_min_distances[i])),
                                    inter ? 3.5f : 2.8f,
                                    IM_COL32(250, 62, 62, 255));
            }
        }
    } else {
        for (int j = j_begin; j < j_end; ++j) {
            const auto& vals = get_joint_series(profile.joints[static_cast<std::size_t>(j)]);
            draw_series(vals, JointCurveColor(j), (j_end - j_begin == 1) ? 2.0f : 1.5f);
        }
    }

    // Current preview cursor vertical line
    const double cur_t = t_start + session->GetPreviewTime();
    const float cur_x = to_x(cur_t);
    dl->AddLine(ImVec2(cur_x, plot_y0), ImVec2(cur_x, plot_y1), IM_COL32(245, 250, 255, 210), 1.5f);

    // Y range axis labels
    char max_buf[32];
    char min_buf[32];
    std::snprintf(max_buf, sizeof(max_buf), "%.3g", y_max);
    std::snprintf(min_buf, sizeof(min_buf), "%.3g", y_min);
    dl->AddText(ImVec2(p0.x + 4.0f, p0.y + 1.0f), IM_COL32(170, 180, 195, 200), max_buf);
    dl->AddText(ImVec2(p0.x + 4.0f, p1.y - 13.0f), IM_COL32(170, 180, 195, 200), min_buf);

    // Hover readout tooltip
    if (hovered) {
        const double frac = std::clamp(
                static_cast<double>((ImGui::GetIO().MousePos.x - plot_x0) / plot_w), 0.0, 1.0);
        const double hover_t = t_start + frac * t_span;
        auto it = std::lower_bound(times.begin(), times.end(), hover_t);
        std::size_t si = static_cast<std::size_t>(std::distance(times.begin(), it));
        if (si >= S) si = S - 1;
        if (si > 0 && std::abs(times[si - 1] - hover_t) < std::abs(times[si] - hover_t)) {
            --si;
        }
        ImGui::BeginTooltip();
        ImGui::Text("t = %.3f s (sample %zu/%zu)", times[si] - t_start, si + 1, S);
        if (is_clearance) {
            const bool inter = si < profile.clearance_mesh_intersection.size() &&
                               profile.clearance_mesh_intersection[si] != 0;
            const bool viol = si < profile.clearance_margin_violation.size() &&
                              profile.clearance_margin_violation[si] != 0;
            const bool is_self = si < profile.clearance_is_self.size() &&
                                 profile.clearance_is_self[si] != 0;
            const double req_m = si < profile.clearance_required_margins.size()
                    ? profile.clearance_required_margins[si]
                    : (is_self ? profile.self_margin : profile.world_margin);
            const char* kind = is_self ? "self" : "world";
            if (inter) {
                ImGui::TextColored(ImVec4(0.98f, 0.30f, 0.30f, 1.0f),
                                   "Mesh intersection (%s; depth unknown)", kind);
            } else if (viol) {
                ImGui::TextColored(ImVec4(0.98f, 0.30f, 0.30f, 1.0f),
                                   "Clearance: %.4f m (%.1f mm < %.1f mm %s margin)",
                                   profile.clearance_min_distances[si],
                                   profile.clearance_min_distances[si] * 1000.0,
                                   req_m * 1000.0,
                                   kind);
            } else {
                ImGui::Text("Clearance: %.4f m (%.1f mm, req %.1f mm %s)",
                            profile.clearance_min_distances[si],
                            profile.clearance_min_distances[si] * 1000.0,
                            req_m * 1000.0,
                            kind);
            }
        } else {
            for (int j = j_begin; j < j_end; ++j) {
                const auto& jp = profile.joints[static_cast<std::size_t>(j)];
                const auto& vals = get_joint_series(jp);
                if (si < vals.size()) {
                    ImGui::Text("%s: %.4f", jp.joint_name.c_str(), vals[si]);
                }
            }
        }
        ImGui::EndTooltip();
    }

    // Explicit sampled peak readout (distinguished from continuous spline bounds).
    if (!is_clearance && !profile.joints.empty()) {
        if (joint_filter >= 0 && joint_filter < J) {
            const TrajectoryJointProfile& jp = profile.joints[static_cast<std::size_t>(joint_filter)];
            if (channel == 0) {
                ImGui::TextDisabled("Sampled range: [%.3f, %.3f] (discrete samples)",
                                    jp.sampled_min_position, jp.sampled_max_position);
            } else {
                const double peak = (channel == 1) ? jp.sampled_peak_velocity
                                                   : ((channel == 2) ? jp.sampled_peak_acceleration
                                                                     : jp.sampled_peak_jerk);
                const double lim = (channel == 1) ? jp.velocity_limit
                                                  : ((channel == 2) ? jp.acceleration_limit : jp.jerk_limit);
                if (std::isfinite(lim) && lim > 1e-9) {
                    ImGui::TextDisabled("Sampled peak: %.3f (%.1f%% of %.3f limit; discrete samples)",
                                        peak, (peak / lim) * 100.0, lim);
                } else {
                    ImGui::TextDisabled("Sampled peak: %.3f (limit unbounded; discrete samples)", peak);
                }
            }
        } else {
            double worst_val = 0.0;
            std::string worst_name;
            for (const TrajectoryJointProfile& jp : profile.joints) {
                const double v = (channel == 0) ? std::max(std::abs(jp.sampled_min_position), std::abs(jp.sampled_max_position))
                                                : ((channel == 1) ? jp.sampled_peak_velocity
                                                                  : ((channel == 2) ? jp.sampled_peak_acceleration
                                                                                    : jp.sampled_peak_jerk));
                if (v >= worst_val) {
                    worst_val = v;
                    worst_name = jp.joint_name;
                }
            }
            ImGui::TextDisabled("Sampled max across %d joints: %.3f (%s; discrete samples)",
                                J, worst_val, worst_name.c_str());
        }
    } else if (is_clearance) {
        ImGui::TextDisabled("Clearance profile (%zu samples; red=self margin %.3fm, amber=world margin %.3fm)",
                            S, profile.self_margin, profile.world_margin);
    }
}

const char* ExecutionStateLabel(TrajectoryExecutionState state) {
    switch (state) {
        case TrajectoryExecutionState::Idle: return "Idle";
        case TrajectoryExecutionState::Initializing: return "Initializing";
        case TrajectoryExecutionState::Executing: return "Executing";
        case TrajectoryExecutionState::HoldingGoal: return "Holding Goal";
        case TrajectoryExecutionState::Aborted: return "Aborted";
        case TrajectoryExecutionState::Faulted: return "Faulted";
    }
    return "Unknown";
}

ImVec4 ExecutionStateColor(TrajectoryExecutionState state) {
    switch (state) {
        case TrajectoryExecutionState::Initializing: return ImVec4(0.32f, 0.72f, 0.98f, 1.0f);
        case TrajectoryExecutionState::Executing: return ImVec4(0.22f, 0.88f, 0.44f, 1.0f);
        case TrajectoryExecutionState::HoldingGoal: return ImVec4(0.28f, 0.92f, 0.68f, 1.0f);
        case TrajectoryExecutionState::Aborted: return ImVec4(0.98f, 0.62f, 0.16f, 1.0f);
        case TrajectoryExecutionState::Faulted: return ImVec4(0.95f, 0.30f, 0.30f, 1.0f);
        case TrajectoryExecutionState::Idle:
        default: return ImVec4(0.70f, 0.74f, 0.80f, 1.0f);
    }
}

const char* ExecutionAbortReasonLabel(TrajectoryExecutionAbortReason reason) {
    switch (reason) {
        case TrajectoryExecutionAbortReason::None: return "None";
        case TrajectoryExecutionAbortReason::UnexpectedContact: return "Unexpected Contact";
        case TrajectoryExecutionAbortReason::JointTrackingErrorExceeded: return "Joint Error Exceeded";
        case TrajectoryExecutionAbortReason::NonFiniteState: return "Non-Finite State";
        case TrajectoryExecutionAbortReason::CommandRejected: return "Command Rejected";
        case TrajectoryExecutionAbortReason::SimulationFaulted: return "Simulation Faulted";
        case TrajectoryExecutionAbortReason::StartAlignmentFailed: return "Start Alignment Failed";
        case TrajectoryExecutionAbortReason::ExternalSessionInterrupted: return "Session Interrupted";
    }
    return "Unknown";
}

const char* GainPresetLabel(TrajectoryGainPreset preset) {
    switch (preset) {
        case TrajectoryGainPreset::Default: return "Default";
        case TrajectoryGainPreset::Soft: return "Soft";
        case TrajectoryGainPreset::Stiff: return "Stiff";
        case TrajectoryGainPreset::Custom: return "Custom";
    }
    return "Default";
}

void DrawExecutionStatsSummary(const TrajectoryExecutionStats& stats,
                               const TrajectoryExecutionDiagnostics& diag) {
    ImGui::Text("Progress: %.3f / %.3f s  (%llu steps)",
                stats.current_time_s,
                stats.trajectory_duration_s,
                static_cast<unsigned long long>(stats.executed_steps));
    ImGui::Text("Start Alignment Error: %.5f rad", stats.start_position_error_rad);
    if (!stats.peak_joint_error_joint_name.empty()) {
        ImGui::Text("Joint Error: peak %.4f rad (%s @ %.3fs) | RMS %.4f rad",
                    stats.peak_joint_error_rad,
                    stats.peak_joint_error_joint_name.c_str(),
                    stats.peak_joint_error_time_s,
                    stats.rms_joint_error_rad);
    } else {
        ImGui::Text("Joint Error: peak %.4f rad | RMS %.4f rad",
                    stats.peak_joint_error_rad,
                    stats.rms_joint_error_rad);
    }
    ImGui::Text("EE Error: peak %.2f mm (@ %.3fs) | RMS %.2f mm",
                stats.peak_ee_error_m * 1000.0,
                stats.peak_ee_error_time_s,
                stats.rms_ee_error_m * 1000.0);
    if (stats.goal_reached) {
        if (stats.settling_window_completed) {
            ImGui::TextColored(ImVec4(0.28f, 0.92f, 0.68f, 1.0f),
                               "Goal Settled: EE %.2f mm (max %.2f mm) | Joint %.4f rad",
                               stats.settling_ee_error_m * 1000.0,
                               stats.max_settled_ee_error_m * 1000.0,
                               stats.settling_joint_error_rad);
        } else {
            ImGui::TextColored(ImVec4(0.32f, 0.72f, 0.98f, 1.0f),
                               "Goal Reached at %.3f s (settling window in progress...)",
                               stats.goal_reached_time_s);
        }
    }
    if (stats.effort_saturation_steps > 0) {
        ImGui::TextColored(ImVec4(0.98f, 0.68f, 0.20f, 1.0f),
                           "Effort Saturation: %llu steps (%llu joint events)",
                           static_cast<unsigned long long>(stats.effort_saturation_steps),
                           static_cast<unsigned long long>(stats.effort_saturation_joint_events));
    } else {
        ImGui::TextDisabled("Effort Saturation: 0 steps");
    }
    if (stats.unexpected_contact_count > 0) {
        ImGui::TextColored(ImVec4(0.95f, 0.30f, 0.30f, 1.0f),
                           "Unexpected Contacts: %llu (%llu steps, peak %.2f N%s%s)",
                           static_cast<unsigned long long>(stats.unexpected_contact_count),
                           static_cast<unsigned long long>(stats.unexpected_contact_steps),
                           stats.peak_unexpected_contact_force_n,
                           stats.last_unexpected_contact_pair.empty() ? "" : ", ",
                           stats.last_unexpected_contact_pair.c_str());
    } else {
        ImGui::TextDisabled("Unexpected Contacts: 0");
    }
    if (diag.abort_reason != TrajectoryExecutionAbortReason::None) {
        ImGui::TextColored(ExecutionStateColor(diag.state),
                           "Abort Reason: %s (t = %.3f s)",
                           ExecutionAbortReasonLabel(diag.abort_reason),
                           stats.abort_time_s);
    }
}

struct TelemetryPlotDrawStats {
    std::size_t sample_count = 0;
    std::size_t plot_stride = 1;
    std::size_t saturation_sample_count = 0;
    std::size_t contact_sample_count = 0;
    std::size_t drawn_saturation_markers = 0;
    std::size_t drawn_contact_markers = 0;
};

bool DrawExecutionTelemetryPlot(const TrajectoryExecutionSession* exec,
                                int& channel,
                                int& selected_joint_idx,
                                TelemetryPlotDrawStats* out_stats = nullptr) {
    if (out_stats != nullptr) {
        *out_stats = {};
    }
    if (exec == nullptr) {
        return false;
    }
    const auto& samples = exec->GetTelemetrySamples();
    const auto& joint_names = exec->GetJointNames();
    const TrajectoryExecutionConfig& ecfg = exec->GetActiveConfig();

    static constexpr const char* kExecChannels[] = {"Joint Err", "EE Err", "Joint Track", "Effort"};
    for (int c = 0; c < 4; ++c) {
        if (c > 0) ImGui::SameLine();
        const bool sel = (channel == c);
        if (sel) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.20f, 0.56f, 0.72f, 1.0f));
        }
        ImGui::PushID(c);
        if (ImGui::SmallButton(kExecChannels[c])) {
            channel = c;
        }
        ImGui::PopID();
        if (sel) {
            ImGui::PopStyleColor();
        }
    }

    const int J = static_cast<int>(joint_names.size());
    if (J > 0) {
        selected_joint_idx = std::clamp(selected_joint_idx, 0, J - 1);
    } else {
        selected_joint_idx = 0;
    }

    if ((channel == 2 || channel == 3) && J > 0) {
        ImGui::SetNextItemWidth(170.0f);
        if (ImGui::BeginCombo("Telemetry Joint##exec_joint",
                              joint_names[static_cast<std::size_t>(selected_joint_idx)].c_str())) {
            for (int j = 0; j < J; ++j) {
                ImGui::PushID(j);
                if (ImGui::Selectable(joint_names[static_cast<std::size_t>(j)].c_str(),
                                      selected_joint_idx == j)) {
                    selected_joint_idx = j;
                }
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
    }

    if (samples.empty()) {
        ImGui::TextDisabled("Waiting for closed-loop telemetry samples...");
        return false;
    }

    const std::size_t S = samples.size();
    const double t_start = samples.front().time_s;
    const double t_end = std::max(samples.back().time_s, t_start + 1e-6);
    const double t_span = std::max(1e-6, t_end - t_start);

    auto sample_primary = [&](std::size_t idx) -> double {
        const auto& s = samples[idx];
        switch (channel) {
            case 0: return s.max_joint_error_rad;
            case 1: return s.ee_error_m * 1000.0;
            case 2:
                return (selected_joint_idx < s.q_meas.size())
                               ? s.q_meas[selected_joint_idx]
                               : 0.0;
            case 3:
            default:
                return (selected_joint_idx < s.effort_meas.size())
                               ? s.effort_meas[selected_joint_idx]
                               : s.max_abs_effort;
        }
    };
    auto sample_reference = [&](std::size_t idx) -> double {
        const auto& s = samples[idx];
        return (selected_joint_idx < s.q_ref.size()) ? s.q_ref[selected_joint_idx] : 0.0;
    };

    double y_min = std::numeric_limits<double>::infinity();
    double y_max = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < S; ++i) {
        const double v = sample_primary(i);
        if (std::isfinite(v)) {
            y_min = std::min(y_min, v);
            y_max = std::max(y_max, v);
        }
        if (channel == 2) {
            const double vr = sample_reference(i);
            if (std::isfinite(vr)) {
                y_min = std::min(y_min, vr);
                y_max = std::max(y_max, vr);
            }
        }
    }
    if (channel == 0 || channel == 1) {
        y_min = std::min(y_min, 0.0);
    }
    if (channel == 0 && ecfg.max_joint_error_abort_rad > 0.0) {
        y_max = std::max(y_max, ecfg.max_joint_error_abort_rad * 1.05);
    }
    if (!std::isfinite(y_min) || !std::isfinite(y_max)) {
        y_min = -1.0;
        y_max = 1.0;
    }
    double y_range = y_max - y_min;
    if (y_range < 1e-6) {
        y_min -= 0.05;
        y_max += 0.05;
        y_range = 0.10;
    } else {
        y_min -= 0.08 * y_range;
        y_max += 0.08 * y_range;
        y_range = y_max - y_min;
    }

    const float avail_w = std::max(140.0f, ImGui::GetContentRegionAvail().x);
    constexpr float kPlotH = 124.0f;
    const ImVec2 p0 = ImGui::GetCursorScreenPos();
    const ImVec2 p1(p0.x + avail_w, p0.y + kPlotH);
    ImGui::InvisibleButton("##mp_exec_telemetry_canvas", ImVec2(avail_w, kPlotH));
    const bool hovered = ImGui::IsItemHovered();

    const float plot_x0 = p0.x + 6.0f;
    const float plot_x1 = std::max(plot_x0 + 1.0f, p1.x - 6.0f);
    const float plot_y0 = p0.y + 14.0f;
    const float plot_y1 = std::max(plot_y0 + 1.0f, p1.y - 14.0f);
    const float plot_w = plot_x1 - plot_x0;
    const float plot_h = plot_y1 - plot_y0;

    auto to_x = [&](double t) -> float {
        return plot_x0 + static_cast<float>(std::clamp((t - t_start) / t_span, 0.0, 1.0)) * plot_w;
    };
    auto to_y = [&](double v) -> float {
        const double norm = std::clamp((v - y_min) / y_range, 0.0, 1.0);
        return plot_y1 - static_cast<float>(norm) * plot_h;
    };

    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p0, p1, IM_COL32(20, 24, 30, 235), 4.0f);
    dl->AddRect(p0, p1, IM_COL32(66, 76, 92, 220), 4.0f);

    if (y_min <= 0.0 && y_max >= 0.0) {
        DrawDashedHLine(dl, plot_x0, plot_x1, to_y(0.0), IM_COL32(120, 130, 145, 130), 1.0f);
    }
    if (channel == 0 && ecfg.max_joint_error_abort_rad > 0.0) {
        DrawDashedHLine(dl,
                        plot_x0,
                        plot_x1,
                        to_y(ecfg.max_joint_error_abort_rad),
                        IM_COL32(245, 76, 68, 210),
                        1.2f);
    }

    const std::size_t max_draw_pts = static_cast<std::size_t>(std::max(32.0f, plot_w));
    const std::size_t stride = (S > max_draw_pts) ? std::max<std::size_t>(1, S / max_draw_pts) : 1;

    auto draw_fn_series = [&](auto&& eval_fn, ImU32 col, float thickness) {
        if (S == 1) {
            const double v0 = eval_fn(0);
            if (std::isfinite(v0)) {
                dl->AddCircleFilled(ImVec2(to_x(samples[0].time_s), to_y(v0)), 3.0f, col);
            }
            return;
        }
        double prev_v = eval_fn(0);
        ImVec2 prev(to_x(samples[0].time_s), to_y(prev_v));
        bool prev_ok = std::isfinite(prev_v);
        for (std::size_t i = stride; i < S; i += stride) {
            const double cur_v = eval_fn(i);
            const ImVec2 cur(to_x(samples[i].time_s), to_y(cur_v));
            const bool cur_ok = std::isfinite(cur_v);
            if (prev_ok && cur_ok) {
                dl->AddLine(prev, cur, col, thickness);
            }
            prev = cur;
            prev_ok = cur_ok;
        }
        if ((S - 1) % stride != 0) {
            const double last_v = eval_fn(S - 1);
            if (prev_ok && std::isfinite(last_v)) {
                dl->AddLine(prev, ImVec2(to_x(samples[S - 1].time_s), to_y(last_v)), col, thickness);
            }
        }
    };

    if (channel == 2) {
        draw_fn_series(sample_reference, IM_COL32(68, 206, 245, 225), 1.6f);
        draw_fn_series(sample_primary, IM_COL32(62, 236, 128, 245), 2.0f);
    } else {
        const ImU32 line_col = (channel == 0)
                                       ? IM_COL32(248, 178, 72, 240)
                                       : ((channel == 1)
                                                  ? IM_COL32(76, 224, 168, 240)
                                                  : IM_COL32(199, 125, 255, 240));
        draw_fn_series(sample_primary, line_col, 2.0f);
    }

    // Highlight ALL unexpected contact / saturation events independently of curve stride so
    // brief single-step events are never dropped when S > max_draw_pts (coalesced per horizontal pixel).
    std::size_t sat_samples = 0;
    std::size_t contact_samples = 0;
    std::size_t drawn_sat_markers = 0;
    std::size_t drawn_contact_markers = 0;
    int last_sat_px = std::numeric_limits<int>::min();
    int last_contact_px = std::numeric_limits<int>::min();
    for (std::size_t i = 0; i < S; ++i) {
        const auto& s = samples[i];
        if (s.any_effort_saturated) {
            ++sat_samples;
        }
        if (s.unexpected_contact) {
            ++contact_samples;
        }
        if (channel == 3 && s.any_effort_saturated) {
            const double v = sample_primary(i);
            if (std::isfinite(v)) {
                const float x = to_x(s.time_s);
                const int px = static_cast<int>(std::floor(x - plot_x0));
                if (px != last_sat_px) {
                    dl->AddCircleFilled(ImVec2(x, to_y(v)), 2.8f, IM_COL32(252, 168, 48, 255));
                    last_sat_px = px;
                    ++drawn_sat_markers;
                }
            }
        }
        if (s.unexpected_contact) {
            const double v = sample_primary(i);
            if (std::isfinite(v)) {
                const float x = to_x(s.time_s);
                const int px = static_cast<int>(std::floor(x - plot_x0));
                if (px != last_contact_px) {
                    if (channel == 3 && s.any_effort_saturated) {
                        dl->AddCircle(ImVec2(x, to_y(v)), 4.4f, IM_COL32(252, 168, 48, 255), 0, 1.5f);
                    }
                    dl->AddCircleFilled(ImVec2(x, to_y(v)), 3.2f, IM_COL32(250, 62, 62, 255));
                    last_contact_px = px;
                    ++drawn_contact_markers;
                }
            }
        }
    }
    if (out_stats != nullptr) {
        out_stats->sample_count = S;
        out_stats->plot_stride = stride;
        out_stats->saturation_sample_count = sat_samples;
        out_stats->contact_sample_count = contact_samples;
        out_stats->drawn_saturation_markers = drawn_sat_markers;
        out_stats->drawn_contact_markers = drawn_contact_markers;
    }

    char max_buf[32];
    char min_buf[32];
    std::snprintf(max_buf, sizeof(max_buf), "%.3g", y_max);
    std::snprintf(min_buf, sizeof(min_buf), "%.3g", y_min);
    dl->AddText(ImVec2(p0.x + 4.0f, p0.y + 1.0f), IM_COL32(170, 180, 195, 200), max_buf);
    dl->AddText(ImVec2(p0.x + 4.0f, p1.y - 13.0f), IM_COL32(170, 180, 195, 200), min_buf);

    if (hovered) {
        const float mouse_x = ImGui::GetIO().MousePos.x;
        const double frac = std::clamp(
                static_cast<double>((mouse_x - plot_x0) / plot_w), 0.0, 1.0);
        const double hover_t = t_start + frac * t_span;
        std::size_t si = 0;
        double best_dt = std::abs(samples[0].time_s - hover_t);
        std::size_t event_si = S;
        double best_event_dt = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < S; ++i) {
            const double dt = std::abs(samples[i].time_s - hover_t);
            if (dt < best_dt) {
                best_dt = dt;
                si = i;
            }
            const bool is_event = samples[i].unexpected_contact ||
                                  (channel == 3 && samples[i].any_effort_saturated);
            if (is_event && std::abs(to_x(samples[i].time_s) - mouse_x) <= 1.5f && dt < best_event_dt) {
                best_event_dt = dt;
                event_si = i;
            }
        }
        if (event_si < S) {
            si = event_si;
        }
        const auto& s = samples[si];
        ImGui::BeginTooltip();
        ImGui::Text("t = %.3f s (sample %zu/%zu)", s.time_s, si + 1, S);
        if (channel == 0) {
            ImGui::Text("Max Joint Error: %.4f rad", s.max_joint_error_rad);
        } else if (channel == 1) {
            ImGui::Text("EE Error: %.2f mm", s.ee_error_m * 1000.0);
        } else if (channel == 2 && selected_joint_idx < s.q_ref.size() && selected_joint_idx < s.q_meas.size()) {
            const double q_r = s.q_ref[selected_joint_idx];
            const double q_m = s.q_meas[selected_joint_idx];
            ImGui::Text("q_ref: %.4f rad | q_meas: %.4f rad | err: %+.4f rad", q_r, q_m, q_m - q_r);
        } else if (channel == 3) {
            ImGui::Text("Effort: %.3f (max |tau| %.3f%s)",
                        sample_primary(si),
                        s.max_abs_effort,
                        s.any_effort_saturated ? ", SATURATED" : "");
        }
        if (s.unexpected_contact) {
            ImGui::TextColored(ImVec4(0.95f, 0.30f, 0.30f, 1.0f), "Unexpected contact active");
        }
        ImGui::EndTooltip();
    }

    if (channel == 2) {
        ImGui::TextDisabled("Cyan = q_ref | Green = q_meas (%zu samples)", S);
    } else if (channel == 0) {
        ImGui::TextDisabled("Max joint error (rad); red dashed = abort threshold (%zu samples)", S);
    } else if (channel == 1) {
        ImGui::TextDisabled("End-effector tracking error (mm; %zu samples)", S);
    } else {
        ImGui::TextDisabled("Joint effort (Nm / N); amber dot = saturated (%zu samples)", S);
    }
    return true;
}

} // namespace

MotionPlanningPanel::MotionPlanningPanel() {
    SetName("MotionPlanningPanel");
    SetImGuiWindow("Motion Planning", "motion_planning");
}

void MotionPlanningPanel::OnImGuiContent() {
    execution_ui_state_ = {};

    auto* editor = Editor::GetInstanceOrNull();
    if (editor == nullptr) {
        ImGui::TextDisabled("Editor unavailable.");
        return;
    }

    if (!MotionPlanningSession::IsAvailable()) {
        execution_ui_state_.available = false;
        execution_ui_state_.disabled_execute_reason =
                "Rebuild Gobot with GOB_BUILD_COAL=ON to enable C++ motion planning and trajectory execution.";
        ImGui::TextColored(ImVec4(0.95f, 0.65f, 0.25f, 1.0f), "Motion Planning Unavailable");
        ImGui::TextWrapped("Rebuild Gobot with GOB_BUILD_COAL=ON to enable C++ motion planning and MuJoCo trajectory execution.");
        return;
    }

    auto* session = editor->GetMotionPlanningSession();
    auto* bridge = editor->GetPlanningSceneBridge();
    auto* ik_session = editor->GetIKGhostSession();
    auto* exec_session = editor->GetTrajectoryExecutionSession();
    if (session == nullptr || bridge == nullptr) {
        ImGui::TextDisabled("Motion planning session unavailable.");
        return;
    }

    execution_ui_state_.available = TrajectoryExecutionSession::IsAvailable();
    const bool is_play_mode = editor->IsPlayActiveOrResetPending();
    const MotionPlanningDiagnostics diag = session->GetDiagnostics();
    SimulationServer* simulation = SimulationServer::HasInstance()
                                           ? SimulationServer::GetInstance()
                                           : nullptr;
    const bool worker_retiring = (simulation != nullptr && simulation->IsWorkerRetiring());
    if (exec_session != nullptr) {
        execution_ui_state_.observed_state = exec_session->GetState();
    }

    // Status Banner (measure remaining width AFTER "Status: <label>" and always wrap safely)
    ImGui::TextColored(StatusColor(diag.status), "Status: %s", StatusLabel(diag.status));
    if (!diag.status_message.empty() && diag.status != MotionPlanningStatus::Ready) {
        const float used_w = ImGui::GetItemRectSize().x + ImGui::GetStyle().ItemSpacing.x;
        const float remaining_w = ImGui::GetContentRegionAvail().x - used_w;
        const float msg_w = ImGui::CalcTextSize(diag.status_message.c_str()).x + 18.0f;
        if (remaining_w >= msg_w) {
            ImGui::SameLine();
            ImGui::TextDisabled("- %s", diag.status_message.c_str());
        } else {
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextDisabled("%s", diag.status_message.c_str());
            ImGui::PopTextWrapPos();
        }
    }
    if (is_play_mode) {
        if (exec_session != nullptr && exec_session->IsActive()) {
            const bool restart_pending = exec_session->IsRestartPending();
            execution_ui_state_.showing_active_execution = true;
            execution_ui_state_.restart_pending = restart_pending;
            execution_ui_state_.can_stop = true;
            execution_ui_state_.can_restart = !restart_pending;
            execution_ui_state_.disabled_execute_reason =
                    "Trajectory execution is already active; stop or restart it below.";

            const TrajectoryExecutionDiagnostics ediag = exec_session->GetDiagnostics();
            ImGui::Separator();
            ImGui::TextColored(ExecutionStateColor(ediag.state),
                               "MuJoCo Execution: %s",
                               restart_pending ? "Restarting" : ExecutionStateLabel(ediag.state));
            ImGui::SameLine();
            ImGui::TextDisabled("(%s%s)",
                                ediag.is_asynchronous ? "Async" : "Sync",
                                (simulation != nullptr && simulation->IsPaused()) ? ", Paused" : "");
            if (!ediag.status_message.empty()) {
                if (ediag.state == TrajectoryExecutionState::Aborted ||
                    ediag.state == TrajectoryExecutionState::Faulted) {
                    ImGui::PushTextWrapPos(0.0f);
                    ImGui::TextColored(ExecutionStateColor(ediag.state), "%s", ediag.status_message.c_str());
                    ImGui::PopTextWrapPos();
                } else {
                    ImGui::TextWrapped("%s", ediag.status_message.c_str());
                }
            }

            if (ImGui::Button("Stop Execution##exec_stop")) {
                exec_session->Stop();
            }
            ImGui::SameLine();
            ImGui::BeginDisabled(!execution_ui_state_.can_restart);
            if (ImGui::Button(restart_pending ? "Restarting...##exec_restart" : "Restart##exec_restart")) {
                if (!exec_session->Restart(editor, session)) {
                    last_action_note_ = exec_session->GetLastError();
                } else {
                    last_action_note_.clear();
                }
            }
            ImGui::EndDisabled();
            if (!execution_ui_state_.can_restart &&
                ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                ImGui::SetTooltip("Waiting for previous physics worker to stop before restarting.");
            }

            // Live 3D execution overlay toggles (safe to flip during active execution).
            const TrajectoryExecutionConfig& active_cfg = exec_session->GetActiveConfig();
            bool show_ref_ee = active_cfg.show_reference_ee_path;
            bool show_act_ee = active_cfg.show_actual_ee_trail;
            bool show_ref_ghost = active_cfg.show_reference_ghost;
            bool vis_changed = false;
            if (ImGui::Checkbox("Ref EE Path##exec_vis", &show_ref_ee)) vis_changed = true;
            ImGui::SameLine();
            if (ImGui::Checkbox("Actual EE Trail##exec_vis", &show_act_ee)) vis_changed = true;
            ImGui::SameLine();
            if (ImGui::Checkbox("Ref Ghost##exec_vis", &show_ref_ghost)) vis_changed = true;
            if (vis_changed) {
                exec_session->SetVisualOverlayOptions(show_ref_ee, show_act_ee, show_ref_ghost);
            }

            ImGui::Separator();
            if (ImGui::CollapsingHeader("Closed-Loop Metrics", ImGuiTreeNodeFlags_DefaultOpen)) {
                DrawExecutionStatsSummary(ediag.stats, ediag);
            }
            if (ImGui::CollapsingHeader("Real-Time Telemetry", ImGuiTreeNodeFlags_DefaultOpen)) {
                TelemetryPlotDrawStats plot_stats;
                execution_ui_state_.showing_telemetry_plot = DrawExecutionTelemetryPlot(
                        exec_session, exec_telemetry_channel_, exec_telemetry_joint_idx_, &plot_stats);
                execution_ui_state_.telemetry_sample_count = plot_stats.sample_count;
                execution_ui_state_.telemetry_plot_stride = plot_stats.plot_stride;
                execution_ui_state_.telemetry_saturation_sample_count = plot_stats.saturation_sample_count;
                execution_ui_state_.telemetry_contact_sample_count = plot_stats.contact_sample_count;
                execution_ui_state_.telemetry_drawn_saturation_markers = plot_stats.drawn_saturation_markers;
                execution_ui_state_.telemetry_drawn_contact_markers = plot_stats.drawn_contact_markers;
            }
        } else {
            execution_ui_state_.disabled_execute_reason =
                    "Stop Play Mode before executing a trajectory in MuJoCo.";
            ImGui::TextColored(ImVec4(0.98f, 0.62f, 0.16f, 1.0f),
                               "Planning is paused during Play Mode.");
            ImGui::TextWrapped("Cached start/goal and planned trajectory are preserved and will restore when Play stops.");
        }
        if (session->HasTrajectory()) {
            ImGui::Separator();
            ImGui::Text("Cached Trajectory: %.3f s  |  Waypoints: %d (order %d)",
                        diag.trajectory_duration_s,
                        diag.num_waypoints,
                        diag.spline_order);
        }
        return;
    }

    // Robot Selection (explicit ObjectID pinning for multi-robot scenes)
    std::vector<Robot3D*> robots;
    CollectRobotsRecursive(editor->GetActiveSceneRoot(), robots);
    if (robots.empty()) {
        ImGui::Separator();
        ImGui::TextWrapped("No Robot3D found in the active scene.");
        return;
    }

    const ObjectID pinned_id = session->GetPinnedRobotId();
    std::string current_robot_label = "Auto";
    if (pinned_id.IsValid()) {
        for (Robot3D* r : robots) {
            if (r->GetInstanceId() == pinned_id) {
                current_robot_label = r->GetName();
                break;
            }
        }
    } else if (bridge->IsReady()) {
        current_robot_label = "Auto (" + bridge->GetRobotName() + ")";
    }

    if (ImGui::BeginCombo("Robot", current_robot_label.c_str())) {
        const bool is_auto = !pinned_id.IsValid();
        if (ImGui::Selectable("Auto (Follow Selection)", is_auto)) {
            session->SetPinnedRobotId(ObjectID{});
        }
        for (Robot3D* r : robots) {
            const bool selected = (pinned_id == r->GetInstanceId());
            const std::string item_id = r->GetName() + "##robot_" +
                                        std::to_string(static_cast<std::uint64_t>(r->GetInstanceId()));
            if (ImGui::Selectable(item_id.c_str(), selected)) {
                session->SetPinnedRobotId(r->GetInstanceId());
            }
        }
        ImGui::EndCombo();
    }

    if (!bridge->IsReady()) {
        ImGui::Separator();
        if (bridge->HasSyncError()) {
            ImGui::TextColored(ImVec4(0.95f, 0.30f, 0.30f, 1.0f), "Sync Error:");
            ImGui::TextWrapped("%s", bridge->GetLastSyncError().c_str());
        } else {
            ImGui::TextDisabled("Waiting for robot synchronization...");
        }
        return;
    }

    MotionPlanningConfig cfg = session->GetConfig();
    bool cfg_changed = false;

    // End-Effector Link selector
    const auto& link_names = bridge->GetLinkNames();
    std::string active_ee = cfg.end_effector_link;
    if (active_ee.empty()) {
        const int def_id = bridge->GetDefaultEndEffectorLinkId();
        if (def_id >= 0 && static_cast<std::size_t>(def_id) < link_names.size()) {
            active_ee = link_names[static_cast<std::size_t>(def_id)];
        }
    }
    if (ImGui::BeginCombo("End Effector", active_ee.empty() ? "<none>" : active_ee.c_str())) {
        for (const std::string& lname : link_names) {
            const bool sel = (lname == active_ee);
            if (ImGui::Selectable(lname.c_str(), sel)) {
                cfg.end_effector_link = lname;
                cfg_changed = true;
            }
        }
        ImGui::EndCombo();
    }

    // Active Joints / Planning Group selector (maps selected joint names -> active_mask on snapshot)
    const auto& joint_names = bridge->GetJointNames();
    if (ImGui::Checkbox("All Joints Active", &cfg.use_all_joints)) {
        if (!cfg.use_all_joints && cfg.selected_joint_names.empty()) {
            cfg.selected_joint_names = joint_names;
        }
        cfg_changed = true;
    }
    if (!cfg.use_all_joints && !joint_names.empty()) {
        if (ImGui::TreeNode("Active Joint Selection")) {
            std::unordered_set<std::string> selected_set(cfg.selected_joint_names.begin(),
                                                         cfg.selected_joint_names.end());
            bool list_changed = false;
            for (const std::string& jname : joint_names) {
                bool checked = selected_set.contains(jname);
                if (ImGui::Checkbox(jname.c_str(), &checked)) {
                    if (checked) {
                        selected_set.insert(jname);
                    } else {
                        selected_set.erase(jname);
                    }
                    list_changed = true;
                }
            }
            if (list_changed) {
                cfg.selected_joint_names.clear();
                for (const std::string& jname : joint_names) {
                    if (selected_set.contains(jname)) {
                        cfg.selected_joint_names.push_back(jname);
                    }
                }
                cfg_changed = true;
            }
            ImGui::TreePop();
        }
    }

    ImGui::Separator();

    // Start & Goal Capture Controls
    ImGui::Text("Start / Goal");
    if (ImGui::Button("Start = Current")) {
        if (session->CaptureStartFromCurrentRobot()) {
            last_action_note_.clear();
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Goal = Current")) {
        if (session->CaptureGoalFromCurrentRobot()) {
            last_action_note_.clear();
        }
    }

    if (ik_session != nullptr) {
        std::string ghost_reason;
        const bool ghost_exact_ok = ik_session->TryGetExactSolvedGoal(
                bridge->GetCurrentSnapshotIdentity(), active_ee, nullptr, &ghost_reason);
        ImGui::BeginDisabled(!ghost_exact_ok);
        if (ImGui::Button("Use IK Ghost")) {
            std::string reason;
            if (session->CaptureGoalFromIKGhost(*ik_session, &reason)) {
                last_action_note_.clear();
            } else {
                last_action_note_ = reason;
            }
        }
        ImGui::EndDisabled();
        if (!ghost_exact_ok && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("%s", ghost_reason.c_str());
        }
        ImGui::SameLine();
        ImGui::BeginDisabled(!session->HasGoalJointPositions());
        if (ImGui::Button("Send Goal -> IK Ghost")) {
            std::string reason;
            if (session->PushGoalToIKGhost(ik_session, &reason)) {
                last_action_note_.clear();
            } else {
                last_action_note_ = reason;
            }
        }
        ImGui::EndDisabled();
    }

    if (session->HasStartJointPositions() && session->HasGoalJointPositions() &&
        session->GetStartJointPositions().size() == session->GetGoalJointPositions().size()) {
        const double dq_norm = (session->GetGoalJointPositions() - session->GetStartJointPositions()).norm();
        ImGui::TextDisabled("DoF: %d | ||q_goal - q_start|| = %.3f",
                            static_cast<int>(session->GetStartJointPositions().size()),
                            dq_norm);
    }
    if (!last_action_note_.empty()) {
        ImGui::TextColored(ImVec4(0.98f, 0.62f, 0.16f, 1.0f), "%s", last_action_note_.c_str());
    }

    ImGui::Separator();

    // Action Buttons: Plan / Re-Plan / Stop / Preview
    const bool is_planning = (diag.status == MotionPlanningStatus::Planning);
    const bool is_stale = (diag.status == MotionPlanningStatus::Stale);

    ImGui::BeginDisabled(is_planning || !session->HasGoalJointPositions());
    if (ImGui::Button("Plan")) {
        last_action_note_.clear();
        session->StartPlan();
    }
    ImGui::EndDisabled();

    ImGui::SameLine();
    if (is_stale) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.86f, 0.45f, 0.08f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.96f, 0.54f, 0.14f, 1.0f));
    }
    ImGui::BeginDisabled(is_planning || !session->HasGoalJointPositions());
    if (ImGui::Button("Re-Plan")) {
        last_action_note_.clear();
        session->RePlan();
    }
    ImGui::EndDisabled();
    if (is_stale) {
        ImGui::PopStyleColor(2);
    }

    ImGui::SameLine();
    ImGui::BeginDisabled(!is_planning);
    if (ImGui::Button("Stop")) {
        session->Stop();
    }
    ImGui::EndDisabled();

    ImGui::SameLine();
    ImGui::BeginDisabled(!session->HasTrajectory());
    if (session->IsPreviewPlaying()) {
        if (ImGui::Button("Pause")) {
            session->PausePreview();
        }
    } else {
        if (ImGui::Button("Preview")) {
            session->StartPreview();
        }
    }
    ImGui::EndDisabled();

    ImGui::BeginDisabled(!session->HasTrajectory());
    if (ImGui::SmallButton("Export .gtraj.json...")) {
        editor->OpenExportTrajectoryDialog();
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(is_planning);
    if (ImGui::SmallButton("Import .gtraj.json...")) {
        editor->OpenImportTrajectoryDialog();
    }
    ImGui::EndDisabled();

    if (session->HasTrajectory()) {
        const TrajectoryExecutionEligibility& elig = diag.execution_eligibility;
        if (session->IsTrajectoryExecutable()) {
            ImGui::TextColored(ImVec4(0.22f, 0.88f, 0.44f, 1.0f),
                               "MuJoCo Execution: Eligible");
        } else {
            ImGui::TextColored(ImVec4(0.98f, 0.62f, 0.16f, 1.0f),
                               "MuJoCo Execution: Blocked (Inspection Only)");
            if (!elig.reason.empty()) {
                ImGui::TextWrapped("%s", elig.reason.c_str());
            }
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip(
                    "Snapshot match: %s\nTiming (t0=0, monotonic): %s\nJoint mapping: %s\n"
                    "Dynamics & collision: %s\nInactive joints locked: %s\n"
                    "Stationary start: %s\nStationary goal: %s",
                    elig.snapshot_matches ? "OK" : "FAIL",
                    elig.timing_valid ? "OK" : "FAIL",
                    elig.joint_mapping_ok ? "OK" : "FAIL",
                    elig.dynamics_and_collision_ok ? "OK" : "FAIL",
                    elig.inactive_joints_locked ? "OK" : "FAIL",
                    elig.stationary_start ? "OK" : "FAIL",
                    elig.stationary_goal ? "OK" : "FAIL");
        }
    }

    // MuJoCo Closed-Loop Execution Controls & Settings
    if (exec_session != nullptr) {
        const bool mujoco_available = PhysicsServer::IsBackendAvailable(PhysicsBackendType::MuJoCoCpu);
        std::string block_reason;
        if (!TrajectoryExecutionSession::IsAvailable()) {
            block_reason = "Trajectory execution requires GOB_BUILD_COAL=ON.";
        } else if (!mujoco_available) {
            block_reason = "MuJoCo CPU physics backend is unavailable.";
        } else if (worker_retiring) {
            block_reason = "Previous physics worker is still stopping.";
        } else if (is_planning) {
            block_reason = "Wait for motion planning to finish before executing.";
        } else if (!session->HasTrajectory()) {
            block_reason = "Plan or import a trajectory first.";
        } else if (diag.status == MotionPlanningStatus::Stale) {
            block_reason = "Trajectory is stale after scene or config changes; re-plan before executing.";
        } else if (diag.status != MotionPlanningStatus::Ready) {
            block_reason = "Motion planning session must be Ready before executing in MuJoCo.";
        } else if (!session->IsTrajectoryExecutable()) {
            block_reason = diag.execution_eligibility.reason.empty()
                                   ? "Trajectory failed 6-gate MuJoCo execution certification."
                                   : diag.execution_eligibility.reason;
        }
        execution_ui_state_.can_execute = block_reason.empty();
        execution_ui_state_.disabled_execute_reason = block_reason;

        ImGui::Separator();
        const ImGuiTreeNodeFlags exec_header_flags =
                session->HasTrajectory() ? ImGuiTreeNodeFlags_DefaultOpen : ImGuiTreeNodeFlags_None;
        if (ImGui::CollapsingHeader("MuJoCo Closed-Loop Execution", exec_header_flags)) {
            if (execution_ui_state_.can_execute) {
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.56f, 0.28f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.22f, 0.68f, 0.36f, 1.0f));
            }
            ImGui::BeginDisabled(!execution_ui_state_.can_execute);
            if (ImGui::Button("Execute in MuJoCo##exec_start")) {
                if (!editor->StartTrajectoryExecution()) {
                    last_action_note_ = exec_session->GetLastError();
                } else {
                    last_action_note_.clear();
                }
            }
            ImGui::EndDisabled();
            if (execution_ui_state_.can_execute) {
                ImGui::PopStyleColor(2);
            }
            if (!execution_ui_state_.can_execute &&
                ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                ImGui::SetTooltip("%s", execution_ui_state_.disabled_execute_reason.c_str());
            }

            if (!exec_session->GetLastError().empty()) {
                ImGui::PushTextWrapPos(0.0f);
                ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f),
                                   "Last Execution Error: %s",
                                   exec_session->GetLastError().c_str());
                ImGui::PopTextWrapPos();
            }

            TrajectoryExecutionConfig ecfg = exec_session->GetConfig();
            bool ecfg_changed = false;

            float exec_dt_f = static_cast<float>(ecfg.fixed_time_step);
            if (ImGui::DragFloat("Fixed dt (s)##exec_dt", &exec_dt_f, 0.0002f, 0.0005f, 0.01f, "%.4f")) {
                ecfg.fixed_time_step = std::clamp(static_cast<double>(exec_dt_f), 0.0005, 0.01);
                ecfg_changed = true;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("MuJoCo fixed timestep during closed-loop execution (recommended <= 0.002 s).");
            }

            if (ImGui::Checkbox("Reset Robot to Start##exec_reset", &ecfg.reset_robot_to_start)) {
                ecfg_changed = true;
            }
            ImGui::SameLine();
            if (ImGui::Checkbox("Start Paused##exec_paused", &ecfg.start_paused)) {
                ecfg_changed = true;
            }
            if (!ecfg.reset_robot_to_start) {
                float tol_f = static_cast<float>(ecfg.start_alignment_tolerance_rad);
                if (ImGui::DragFloat("Start Align Tol (rad)##exec_align", &tol_f, 0.005f, 0.0f, 1.0f, "%.3f")) {
                    ecfg.start_alignment_tolerance_rad = std::max(0.0, static_cast<double>(tol_f));
                    ecfg_changed = true;
                }
            }

            if (ImGui::BeginCombo("Gain Preset##exec_gain_preset", GainPresetLabel(ecfg.gain_preset))) {
                static constexpr TrajectoryGainPreset kPresets[] = {
                        TrajectoryGainPreset::Default,
                        TrajectoryGainPreset::Soft,
                        TrajectoryGainPreset::Stiff,
                        TrajectoryGainPreset::Custom,
                };
                for (TrajectoryGainPreset preset : kPresets) {
                    if (ImGui::Selectable(GainPresetLabel(preset), ecfg.gain_preset == preset)) {
                        ecfg.gain_preset = preset;
                        ecfg_changed = true;
                    }
                }
                ImGui::EndCombo();
            }
            if (ecfg.gain_preset == TrajectoryGainPreset::Custom) {
                float kp_f = static_cast<float>(ecfg.custom_gains.position_stiffness);
                float kd_f = static_cast<float>(ecfg.custom_gains.velocity_damping);
                float ki_f = static_cast<float>(ecfg.custom_gains.integral_gain);
                float ic_f = static_cast<float>(ecfg.custom_gains.integral_limit);
                if (ImGui::DragFloat("Custom Kp##exec_kp", &kp_f, 5.0f, 0.0f, 5000.0f, "%.1f")) {
                    ecfg.custom_gains.position_stiffness = std::max(0.0, static_cast<double>(kp_f));
                    ecfg_changed = true;
                }
                if (ImGui::DragFloat("Custom Kd##exec_kd", &kd_f, 0.5f, 0.0f, 500.0f, "%.2f")) {
                    ecfg.custom_gains.velocity_damping = std::max(0.0, static_cast<double>(kd_f));
                    ecfg_changed = true;
                }
                if (ImGui::DragFloat("Custom Ki##exec_ki", &ki_f, 0.5f, 0.0f, 500.0f, "%.2f")) {
                    ecfg.custom_gains.integral_gain = std::max(0.0, static_cast<double>(ki_f));
                    ecfg_changed = true;
                }
                if (ImGui::DragFloat("Integral Clamp##exec_ic", &ic_f, 0.5f, 0.0f, 500.0f, "%.2f")) {
                    ecfg.custom_gains.integral_limit = std::max(0.0, static_cast<double>(ic_f));
                    ecfg_changed = true;
                }
            }

            if (ImGui::Checkbox("Bias Compensation (mj_rne)##exec_bias", &ecfg.compensate_bias)) {
                ecfg_changed = true;
            }
            if (ImGui::Checkbox("Abort on Unexpected Contact##exec_abort_contact",
                                &ecfg.abort_on_unexpected_contact)) {
                ecfg_changed = true;
            }
            if (ecfg.abort_on_unexpected_contact) {
                float cf_f = static_cast<float>(ecfg.unexpected_contact_force_threshold_n);
                if (ImGui::DragFloat("Contact Force Threshold (N)##exec_cf", &cf_f, 0.25f, 0.0f, 500.0f, "%.2f")) {
                    ecfg.unexpected_contact_force_threshold_n = std::max(0.0, static_cast<double>(cf_f));
                    ecfg_changed = true;
                }
            }
            float max_err_f = static_cast<float>(ecfg.max_joint_error_abort_rad);
            if (ImGui::DragFloat("Max Joint Error Abort (rad)##exec_max_err", &max_err_f, 0.01f, 0.0f, 3.14f, "%.3f")) {
                ecfg.max_joint_error_abort_rad = std::max(0.0, static_cast<double>(max_err_f));
                ecfg_changed = true;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Set to 0 to disable tracking error safety abort.");
            }

            if (ImGui::Checkbox("Ref EE Path##exec_cfg_vis", &ecfg.show_reference_ee_path)) {
                ecfg_changed = true;
            }
            ImGui::SameLine();
            if (ImGui::Checkbox("Actual EE Trail##exec_cfg_vis", &ecfg.show_actual_ee_trail)) {
                ecfg_changed = true;
            }
            ImGui::SameLine();
            if (ImGui::Checkbox("Ref Ghost##exec_cfg_vis", &ecfg.show_reference_ghost)) {
                ecfg_changed = true;
            }

            if (ecfg_changed) {
                exec_session->SetConfig(ecfg);
            }

            // Allow post-run inspection of the latest completed/aborted execution metrics & telemetry.
            if (exec_session->GetStats().executed_steps > 0 &&
                ImGui::TreeNode("Last Run Telemetry")) {
                const TrajectoryExecutionDiagnostics last_diag = exec_session->GetDiagnostics();
                DrawExecutionStatsSummary(last_diag.stats, last_diag);
                TelemetryPlotDrawStats plot_stats;
                execution_ui_state_.showing_telemetry_plot = DrawExecutionTelemetryPlot(
                        exec_session, exec_telemetry_channel_, exec_telemetry_joint_idx_, &plot_stats);
                execution_ui_state_.telemetry_sample_count = plot_stats.sample_count;
                execution_ui_state_.telemetry_plot_stride = plot_stats.plot_stride;
                execution_ui_state_.telemetry_saturation_sample_count = plot_stats.saturation_sample_count;
                execution_ui_state_.telemetry_contact_sample_count = plot_stats.contact_sample_count;
                execution_ui_state_.telemetry_drawn_saturation_markers = plot_stats.drawn_saturation_markers;
                execution_ui_state_.telemetry_drawn_contact_markers = plot_stats.drawn_contact_markers;
                ImGui::TreePop();
            }
        }
    }

    // Timeline Scrubber & Curves (shown whenever a planned trajectory is present)
    if (session->HasTrajectory()) {
        ImGui::Separator();
        const TrajectoryTimelineState& tl = session->GetTimelineState();
        const TrajectoryProfileCache& profile = session->GetTrajectoryProfile();
        const TrajectoryDebugOverlayData& dbg = session->GetDebugOverlayData();

        if (ImGui::CollapsingHeader("Timeline & Scrubber", ImGuiTreeNodeFlags_DefaultOpen)) {
            if (ImGui::SmallButton("|<")) {
                session->JumpToWaypoint(0);
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Jump to start (t = 0)");
            ImGui::SameLine();
            if (ImGui::SmallButton("<")) {
                session->StepPreview(-1);
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Step back 1 frame");
            ImGui::SameLine();
            if (tl.playing) {
                if (ImGui::SmallButton("Pause##tl")) session->PausePreview();
            } else {
                if (ImGui::SmallButton("Play##tl")) session->StartPreview();
            }
            ImGui::SameLine();
            if (ImGui::SmallButton(">")) {
                session->StepPreview(1);
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Step forward 1 frame");
            ImGui::SameLine();
            if (ImGui::SmallButton(">|")) {
                const int last_wp = std::max(0, static_cast<int>(profile.waypoint_times.size()) - 1);
                session->JumpToWaypoint(last_wp);
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Jump to end (t = T)");
            ImGui::SameLine();
            ImGui::BeginDisabled(!dbg.has_sampled_clearance);
            if (ImGui::SmallButton("Worst")) {
                session->JumpToWorstClearance();
            }
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                ImGui::SetTooltip("Jump to worst sampled clearance time");
            }
            ImGui::SameLine();
            ImGui::BeginDisabled(!session->IsPreviewActive());
            if (ImGui::SmallButton("Hide")) {
                session->StopPreview();
            }
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                ImGui::SetTooltip("Hide trajectory ghost preview");
            }

            DrawTimelineScrubber(session, profile, dbg);

            int loop_idx = static_cast<int>(tl.loop_mode);
            ImGui::SetNextItemWidth(92.0f);
            if (ImGui::Combo("##loop_mode", &loop_idx, "Once\0Loop\0PingPong\0")) {
                session->SetPreviewLoopMode(static_cast<TrajectoryLoopMode>(loop_idx));
            }
            ImGui::SameLine();
            float speed_f = static_cast<float>(tl.playback_speed);
            ImGui::SetNextItemWidth(90.0f);
            if (ImGui::SliderFloat("##speed", &speed_f, 0.1f, 2.0f, "%.2fx")) {
                session->SetPreviewPlaybackSpeed(static_cast<double>(speed_f));
            }
            ImGui::SameLine();
            ImGui::Text("%.3f / %.3f s", tl.current_time_s, session->GetTrajectoryDuration());

            const CurrentTimeClearanceData& cur_clr = session->GetCurrentTimeClearance();
            if (session->IsPreviewActive() && cur_clr.valid) {
                const char* kind = cur_clr.is_self ? "self" : "world";
                const char* snap_tag = (is_stale && cur_clr.uses_live_snapshot) ? " [live scene]" : "";
                if (cur_clr.mesh_intersection) {
                    ImGui::TextColored(ImVec4(0.95f, 0.30f, 0.30f, 1.0f),
                                       "Cursor Clearance%s: mesh intersection (%s; %s)",
                                       snap_tag,
                                       kind,
                                       cur_clr.shape_pair.c_str());
                } else {
                    const ImVec4 ccol = cur_clr.margin_violation
                            ? ImVec4(0.95f, 0.30f, 0.30f, 1.0f)
                            : ImVec4(0.74f, 0.88f, 0.96f, 1.0f);
                    ImGui::TextColored(ccol,
                                       "Cursor Clearance%s: %.1f mm / %.1f mm %s (%s)",
                                       snap_tag,
                                       cur_clr.min_distance * 1000.0,
                                       cur_clr.required_margin * 1000.0,
                                       kind,
                                       cur_clr.shape_pair.c_str());
                }
            } else if (session->IsPreviewActive() && (cur_clr.query_failed || !cur_clr.error_message.empty())) {
                ImGui::TextColored(ImVec4(0.98f, 0.62f, 0.16f, 1.0f),
                                   "Cursor Clearance: unavailable (%s)",
                                   cur_clr.error_message.empty() ? "query error" : cur_clr.error_message.c_str());
            } else if (!session->IsPreviewActive()) {
                ImGui::TextDisabled("Scrub or click Play to inspect cursor pose and live clearance.");
            }
        }

        if (profile.valid && ImGui::CollapsingHeader("Trajectory Curves (Sampled)")) {
            static constexpr const char* kChannels[] = {"Pos", "Vel", "Acc", "Jerk", "Clearance"};
            for (int c = 0; c < 5; ++c) {
                if (c > 0) ImGui::SameLine();
                const bool sel = (curve_channel_ == c);
                if (sel) {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.20f, 0.52f, 0.78f, 1.0f));
                }
                if (ImGui::SmallButton(kChannels[c])) {
                    curve_channel_ = c;
                }
                if (sel) {
                    ImGui::PopStyleColor();
                }
            }
            if (curve_channel_ != 4 && !profile.joints.empty()) {
                if (selected_joint_filter_ >= static_cast<int>(profile.joints.size())) {
                    selected_joint_filter_ = -1;
                }
                const char* cur_jlabel = (selected_joint_filter_ < 0)
                        ? "All Joints"
                        : profile.joints[static_cast<std::size_t>(selected_joint_filter_)].joint_name.c_str();
                ImGui::SetNextItemWidth(160.0f);
                if (ImGui::BeginCombo("Joint Filter", cur_jlabel)) {
                    if (ImGui::Selectable("All Joints", selected_joint_filter_ < 0)) {
                        selected_joint_filter_ = -1;
                    }
                    for (int j = 0; j < static_cast<int>(profile.joints.size()); ++j) {
                        if (ImGui::Selectable(profile.joints[static_cast<std::size_t>(j)].joint_name.c_str(),
                                              selected_joint_filter_ == j)) {
                            selected_joint_filter_ = j;
                        }
                    }
                    ImGui::EndCombo();
                }
            }
            DrawTrajectoryCurvesPlot(session, profile, curve_channel_, selected_joint_filter_);
        }
    }

    // Debug Overlay Checkboxes
    ImGui::Separator();
    ImGui::Text("Viewport Debug");
    if (ImGui::Checkbox("EE Path", &cfg.show_ee_path)) cfg_changed = true;
    ImGui::SameLine();
    if (ImGui::Checkbox("Witnesses", &cfg.show_collision_witnesses)) cfg_changed = true;
    ImGui::SameLine();
    if (ImGui::Checkbox("Link Spheres", &cfg.show_link_spheres)) cfg_changed = true;

    // Solver Parameters
    if (ImGui::CollapsingHeader("Solver Settings", ImGuiTreeNodeFlags_DefaultOpen)) {
        float margin_f = static_cast<float>(cfg.margin);
        if (ImGui::DragFloat("Self Margin (m)", &margin_f, 0.0005f, 0.0f, 0.10f, "%.4f")) {
            cfg.margin = static_cast<double>(margin_f);
            cfg_changed = true;
        }
        float world_margin_f = static_cast<float>(cfg.world_margin);
        if (ImGui::DragFloat("World Margin (m)", &world_margin_f, 0.001f, 0.0f, 0.20f, "%.4f")) {
            cfg.world_margin = static_cast<double>(world_margin_f);
            cfg_changed = true;
        }
        float vel_f = static_cast<float>(cfg.velocity_scale);
        if (ImGui::SliderFloat("Velocity Scale", &vel_f, 0.05f, 1.0f, "%.2f")) {
            cfg.velocity_scale = static_cast<double>(vel_f);
            cfg_changed = true;
        }
        float acc_f = static_cast<float>(cfg.acceleration_scale);
        if (ImGui::SliderFloat("Accel Scale", &acc_f, 0.05f, 1.0f, "%.2f")) {
            cfg.acceleration_scale = static_cast<double>(acc_f);
            cfg_changed = true;
        }
        float jerk_f = static_cast<float>(cfg.jerk_scale);
        const bool jerk_limited_effective = (cfg.spline_order == 5) && cfg.use_default_jerk_limit;
        if (ImGui::SliderFloat("Jerk Scale", &jerk_f, 0.05f, 1.0f, "%.2f")) {
            cfg.jerk_scale = static_cast<double>(jerk_f);
            cfg_changed = true;
        }
        if (cfg.spline_order == 5 && !jerk_limited_effective) {
            ImGui::TextDisabled("  (Enable Default Jerk Limit below to bound order-5 jerk)");
        }

        const bool toppra_avail = MotionPlanningSession::IsToppraAvailable();
        const char* retimer_label = (cfg.retimer == MotionPlanningRetimer::Toppra) ? "TOPP-RA" : "Builtin";
        if (ImGui::BeginCombo("Retimer", retimer_label)) {
            if (ImGui::Selectable("Builtin", cfg.retimer == MotionPlanningRetimer::Builtin)) {
                cfg.retimer = MotionPlanningRetimer::Builtin;
                cfg_changed = true;
            }
            ImGui::BeginDisabled(!toppra_avail);
            if (ImGui::Selectable(toppra_avail ? "TOPP-RA" : "TOPP-RA (Unavailable)",
                                  cfg.retimer == MotionPlanningRetimer::Toppra)) {
                cfg.retimer = MotionPlanningRetimer::Toppra;
                cfg.stop_at_endpoints = true;
                cfg_changed = true;
            }
            ImGui::EndDisabled();
            if (!toppra_avail && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                ImGui::SetTooltip("Rebuild with GOB_BUILD_TOPPRA=ON to enable TOPP-RA.");
            }
            ImGui::EndCombo();
        }

        int spline_idx = (cfg.spline_order == 5) ? 1 : 0;
        if (ImGui::Combo("Spline Order", &spline_idx, "Cubic (3)\0Quintic (5)\0")) {
            cfg.spline_order = (spline_idx == 1) ? 5 : 3;
            cfg_changed = true;
        }

        float def_acc_f = static_cast<float>(cfg.default_acceleration_limit);
        if (ImGui::DragFloat("Default Accel Limit", &def_acc_f, 0.5f, 0.1f, 1000.0f, "%.1f")) {
            cfg.default_acceleration_limit = static_cast<double>(def_acc_f);
            cfg_changed = true;
        }
        if (ImGui::Checkbox("Use Default Jerk Limit", &cfg.use_default_jerk_limit)) {
            cfg_changed = true;
        }
        if (cfg.use_default_jerk_limit) {
            float def_jerk_f = static_cast<float>(cfg.default_jerk_limit);
            if (ImGui::DragFloat("Default Jerk Limit", &def_jerk_f, 2.0f, 0.5f, 10000.0f, "%.1f")) {
                cfg.default_jerk_limit = static_cast<double>(def_jerk_f);
                cfg_changed = true;
            }
        }

        const bool lock_stop_endpoints = (cfg.retimer == MotionPlanningRetimer::Toppra);
        ImGui::BeginDisabled(lock_stop_endpoints);
        if (ImGui::Checkbox("Stop at Endpoints", &cfg.stop_at_endpoints)) {
            cfg_changed = true;
        }
        ImGui::EndDisabled();
        if (lock_stop_endpoints && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("TOPP-RA requires stationary endpoints in edit-mode planning.");
        }

        if (ImGui::DragInt("Waypoints", &cfg.waypoints, 1.0f, 4, 64)) {
            cfg_changed = true;
        }
        if (ImGui::DragInt("Seeds", &cfg.num_seeds, 1.0f, 1, 8)) {
            cfg_changed = true;
        }
        float timeout_f = static_cast<float>(cfg.timeout_s);
        if (ImGui::DragFloat("Timeout (s)", &timeout_f, 0.1f, 0.2f, 60.0f, "%.1f")) {
            cfg.timeout_s = static_cast<double>(timeout_f);
            cfg_changed = true;
        }
        if (ImGui::Checkbox("Strict CCD", &cfg.strict_ccd)) {
            cfg_changed = true;
        }
        ImGui::SameLine();
        if (ImGui::Checkbox("Global Seeding (BiRRT)", &cfg.use_global_seeding)) {
            cfg_changed = true;
        }
    }

    if (cfg_changed) {
        session->SetConfig(cfg);
    }

    // Diagnostics (explicitly separating Sampled Min Clearance and Strict CCD)
    if (ImGui::CollapsingHeader("Diagnostics", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Text("Solve Time: %.1f ms", diag.total_ms);
        if (session->HasTrajectory()) {
            ImGui::Text("Duration: %.3f s  |  Waypoints: %d (order %d)",
                        diag.trajectory_duration_s,
                        diag.num_waypoints,
                        diag.spline_order);
            if (!diag.seed_strategy.empty()) {
                ImGui::Text("Seed Strategy: %s", diag.seed_strategy.c_str());
            }
            if (!diag.retimer_name.empty()) {
                if (!diag.retimer_solve_path.empty()) {
                    ImGui::Text("Retimer: %s (%s)", diag.retimer_name.c_str(), diag.retimer_solve_path.c_str());
                } else {
                    ImGui::Text("Retimer: %s", diag.retimer_name.c_str());
                }
            }
            if (diag.retimer_used_fallback) {
                ImGui::TextColored(ImVec4(0.98f, 0.62f, 0.16f, 1.0f),
                                   "Retimer Fallback: %s",
                                   diag.retimer_fallback_reason.c_str());
            }
        }

        ImGui::Text("Strict CCD:");
        ImGui::SameLine();
        ImGui::TextColored(StrictCCDColor(diag.strict_ccd_status), "%s", StrictCCDLabel(diag.strict_ccd_status));

        if (diag.has_sampled_clearance) {
            const char* kind = diag.sampled_is_self ? "self" : "world";
            if (diag.sampled_mesh_intersection) {
                ImGui::TextColored(ImVec4(0.95f, 0.30f, 0.30f, 1.0f),
                                   "Worst Sampled Clearance: mesh intersection (%s; depth unknown) @ t=%.3fs",
                                   kind,
                                   diag.sampled_worst_time);
            } else if (diag.sampled_margin_violation) {
                ImGui::TextColored(ImVec4(0.95f, 0.30f, 0.30f, 1.0f),
                                   "Worst Sampled Clearance: %.4f m (< %.4f m %s) @ t=%.3fs",
                                   diag.sampled_min_distance,
                                   diag.sampled_required_margin,
                                   kind,
                                   diag.sampled_worst_time);
            } else {
                ImGui::Text("Worst Sampled Clearance: %.4f m (req %.4f m %s) @ t=%.3fs",
                            diag.sampled_min_distance,
                            diag.sampled_required_margin,
                            kind,
                            diag.sampled_worst_time);
            }
            if (!diag.sampled_shape_pair.empty()) {
                ImGui::TextWrapped("Closest Pair: %s", diag.sampled_shape_pair.c_str());
            }
            if (!diag.has_witness_points) {
                ImGui::TextDisabled("(no witness points available for this pair)");
            }
        } else {
            ImGui::TextDisabled("Worst Sampled Clearance: n/a");
        }
    }
}

} // namespace gobot

GOBOT_REGISTRATION {
    Class_<MotionPlanningPanel>("MotionPlanningPanel")
        .constructor()(CtorAsRawPtr);
};
