/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-10
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/core/object.hpp"
#include "gobot/scene/imgui_node.hpp"

namespace gobot {

class Editor;

// This class is the wrapper of ImGui window.
class GOBOT_EXPORT ImGuiWindow : public ImGuiNode {
    GOBCLASS(ImGuiWindow, ImGuiNode)
public:
    ImGuiWindow();

    FORCE_INLINE bool& IsOpened() { return open_; }

    FORCE_INLINE bool IsClosable() const { return closable_; }

    FORCE_INLINE void SetClosable(bool closable) {
        closable_ = closable;
        if (!closable_) {
            open_ = true;
        }
    }

    FORCE_INLINE void SetOpen(bool open) { open_ = closable_ ? open : true; }

    // Transient render suppression used by temporary panel maximize and bottom-drawer collapse.
    // Never mutates logical open_ state and is never serialized to workspace layouts.
    FORCE_INLINE bool IsRenderSuppressed() const { return render_suppressed_; }
    FORCE_INLINE void SetRenderSuppressed(bool suppressed) { render_suppressed_ = suppressed; }

    void RequestFocus();

    void SetImGuiWindow(const std::string& title, const std::string& id);

    const std::string& GetImGuiWindowTitle() const;

    const std::string& GetImGuiWindowId() const { return imgui_window_id_; }

    std::string GetCanonicalDockName() const;

    FORCE_INLINE int GetImGuiWindowFlags() const { return imgui_window_flags_; }

    FORCE_INLINE void SetImGuiWindowFlag(int flags) { imgui_window_flags_ = flags; }

    FORCE_INLINE void SetImGuiWindowSize(const Vector2f& size, int imgui_cond) {
        window_size_ = std::make_pair(size, imgui_cond);
    }

    FORCE_INLINE void SetImGuiWindowPos(const Vector2f& pos, int imgui_cond = 0, const Vector2f& pivot = Vector2f(0, 0)) {
        window_pos_ = std::tuple(pos, imgui_cond, pivot);
    }

    bool Begin() override;

    void End() override;

protected:
    const std::string& GetImGuiWindowLabel() const;

    bool collapsed_{false};
    bool open_ = true;
    bool closable_ = true;
    bool render_suppressed_{false};
    bool request_focus_{false};
    int imgui_window_flags_{0};
    std::optional<std::pair<Vector2f, int>> window_size_;
    std::optional<std::tuple<Vector2f, int, Vector2f>> window_pos_;

private:
    std::string imgui_window_title_;
    std::string imgui_window_id_;
    mutable std::string imgui_window_label_cache_;
};

}
