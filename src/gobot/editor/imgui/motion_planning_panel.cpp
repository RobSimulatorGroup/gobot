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
#include "gobot/scene/node.hpp"
#include "gobot/scene/robot_3d.hpp"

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
    if (auto* robot = Object::PointerCastTo<Robot3D>(node)) {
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

} // namespace

MotionPlanningPanel::MotionPlanningPanel() {
    SetName("MotionPlanningPanel");
    SetImGuiWindow("Motion Planning", "motion_planning");
}

void MotionPlanningPanel::OnImGuiContent() {
    auto* editor = Editor::GetInstanceOrNull();
    if (editor == nullptr) {
        ImGui::TextDisabled("Editor unavailable.");
        return;
    }

    if (!MotionPlanningSession::IsAvailable()) {
        ImGui::TextColored(ImVec4(0.95f, 0.65f, 0.25f, 1.0f), "Motion Planning Unavailable");
        ImGui::TextWrapped("Rebuild Gobot with GOB_BUILD_COAL=ON to enable C++ motion planning.");
        return;
    }

    auto* session = editor->GetMotionPlanningSession();
    auto* bridge = editor->GetPlanningSceneBridge();
    auto* ik_session = editor->GetIKGhostSession();
    if (session == nullptr || bridge == nullptr) {
        ImGui::TextDisabled("Motion planning session unavailable.");
        return;
    }

    const bool is_play_mode = editor->IsPlayActiveOrResetPending();
    const MotionPlanningDiagnostics diag = session->GetDiagnostics();

    // Status Banner
    ImGui::TextColored(StatusColor(diag.status), "Status: %s", StatusLabel(diag.status));
    if (!diag.status_message.empty() && diag.status != MotionPlanningStatus::Ready) {
        ImGui::SameLine();
        ImGui::TextDisabled("- %s", diag.status_message.c_str());
    }
    if (is_play_mode) {
        ImGui::TextColored(ImVec4(0.98f, 0.62f, 0.16f, 1.0f),
                           "Planning is paused during Play Mode.");
        ImGui::TextWrapped("Cached start/goal and planned trajectory are preserved and will restore when Play stops.");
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
            if (session->PushGoalToIKGhost(ik_session)) {
                last_action_note_.clear();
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
