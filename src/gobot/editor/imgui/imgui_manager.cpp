/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-8
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/imgui/imgui_manager.hpp"
#include "gobot/core/profile.hpp"
#include "gobot/editor/imgui/imgui_utilities.hpp"
#include "gobot/drivers/sdl/sdl_window.hpp"
#include "gobot/platfom.hpp"
#include "gobot/error_macros.hpp"
#include "gobot/log.hpp"
#include "gobot/rendering/render_server.hpp"
#include "imgui.h"
#include "imgui_extension/fonts/RobotoRegular.inl"
#include "imgui_extension/fonts/RobotoBold.inl"
#include "imgui_extension/fonts/MaterialDesign.inl"
#include "imgui_extension/icon_fonts/icons_material_design_icons.h"
#include "imgui_extension/gizmos/ImGuizmo.h"
#include "gobot/drivers/opengl/imgui_renderer.hpp"

#include <SDL.h>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <string_view>
#include <system_error>

namespace gobot {
namespace {

bool IsTruthyEnvVar(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        return false;
    }
    return std::string_view(value) == "1" ||
           std::string_view(value) == "true" ||
           std::string_view(value) == "TRUE" ||
           std::string_view(value) == "yes" ||
           std::string_view(value) == "on";
}

} // namespace

std::filesystem::path ImGuiManager::ResolveConfigDirectory() {
    if (const char* override_dir = std::getenv("GOBOT_CONFIG_DIR");
        override_dir != nullptr && *override_dir != '\0') {
        return std::filesystem::path(override_dir);
    }

#ifdef _WIN32
    if (const char* local_app_data = std::getenv("LOCALAPPDATA");
        local_app_data != nullptr && *local_app_data != '\0') {
        return std::filesystem::path(local_app_data) / "gobot";
    }
    if (const char* user_profile = std::getenv("USERPROFILE");
        user_profile != nullptr && *user_profile != '\0') {
        return std::filesystem::path(user_profile) / ".gobot";
    }
#else
    if (const char* home = std::getenv("HOME"); home != nullptr && *home != '\0') {
        return std::filesystem::path(home) / ".gobot";
    }
#endif
    return {};
}

std::string ImGuiManager::ResolveDefaultImGuiIniPath() {
    const std::filesystem::path config_dir = ResolveConfigDirectory();
    if (config_dir.empty()) {
        return {};
    }
    std::error_code error;
    std::filesystem::create_directories(config_dir, error);
    if (error) {
        return {};
    }
    return (config_dir / "imgui.ini").string();
}

ImGuiManager* ImGuiManager::s_singleton = nullptr;

ImGuiManager::ImGuiManager(WindowInterface* host_window)
    : host_window_(host_window)
{
    ImGui::CreateContext();
    // Always disable Dear ImGui's implicit flat imgui.ini auto-load/auto-save:
    // - Headless/test instances never touch user config or CWD imgui.ini.
    // - Windowed Editor sessions persist sanitized per-workspace layouts atomically via
    //   EditorWorkspaceManager (<config_dir>/workspace_state.json + layouts/*.ini), preserving
    //   legacy <config_dir>/imgui.ini untouched for recoverable migration.
    ImGui::GetIO().IniFilename = nullptr;
    if (host_window_ != nullptr) {
        ini_filename_storage_ = ResolveDefaultImGuiIniPath();
    }
    ui_scale_ = DetectUIScale();
    font_size_ = 18.0f * ui_scale_;
    s_singleton = this;

    ImGui::StyleColorsDark();
    SetImGuiStyle();

    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;       // Enable Keyboard Controls
    //io.ConfigFlags |= ImGuiConfigFlags_NavEnableGamepad;      // Enable Gamepad Controls
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;           // Enable Docking
    if (host_window_ != nullptr) {
        // Multi-viewport OS floating windows are disabled by default to prevent accidental
        // off-window panel detachment; users can explicitly opt in.
        os_floating_viewports_enabled_ = IsTruthyEnvVar("GOBOT_EDITOR_OS_VIEWPORTS");
        if (os_floating_viewports_enabled_) {
            io.ConfigFlags |= ImGuiConfigFlags_ViewportsEnable;
            ImGui::GetStyle().Colors[ImGuiCol_WindowBg].w = 1.0f;
        }

        auto* window = dynamic_cast<SDLWindow*>(host_window_);
        ERR_FAIL_COND_MSG(window == nullptr, "ImGuiManager requires an SDL window.");

        if (RS::GetInstance()->GetRendererType() == RendererType::OpenGL46) {
            imgui_renderer_ = std::make_unique<opengl::ImGuiGLRenderer>();
        } else {
            // TODO(wqq)
        }
        if (imgui_renderer_ != nullptr) {
            imgui_renderer_->Init(window->GetSDL2Window());
        }
    }

    LOG_INFO("ImGui Version : {0}, UI scale: {1}, font size: {2}, OS viewports: {3}",
             IMGUI_VERSION, ui_scale_, font_size_, os_floating_viewports_enabled_);
}

void ImGuiManager::ApplyOsFloatingViewportsConfig(bool enabled) {
    if (ImGui::GetCurrentContext() == nullptr) {
        return;
    }
    ImGuiIO& io = ImGui::GetIO();
    if (enabled) {
        io.ConfigFlags |= ImGuiConfigFlags_ViewportsEnable;
        ImGui::GetStyle().Colors[ImGuiCol_WindowBg].w = 1.0f;
    } else {
        // Only clear ViewportsEnable and let Dear ImGui's UpdateViewportsNewFrame() re-home
        // windows and destroy secondary viewports (index > 0). Never call
        // ImGui::DestroyPlatformWindows() here: it is a shutdown-only API that also clears
        // main_viewport->PlatformHandle and PlatformUserData, causing ImGui_ImplSDL2_ProcessEvent
        // to drop all mouse, wheel, keyboard, and window events on the main editor window.
        io.ConfigFlags &= ~ImGuiConfigFlags_ViewportsEnable;
    }
}

void ImGuiManager::SetOsFloatingViewportsEnabled(bool enabled) {
    if (host_window_ == nullptr) {
        os_floating_viewports_enabled_ = false;
        return;
    }
    os_floating_viewports_enabled_ = enabled;
    ApplyOsFloatingViewportsConfig(enabled);
}

ImGuiManager::~ImGuiManager()
{
    s_singleton = nullptr;
    imgui_renderer_.reset();
    ImGui::DestroyContext();
}

ImGuiManager* ImGuiManager::GetInstance()
{
    ERR_FAIL_COND_V_MSG(s_singleton == nullptr, nullptr, "Must call this after initialize ImGuiManager");
    return s_singleton;
}

void ImGuiManager::BeginFrame() {
    GOBOT_PROFILE_ZONE("ImGui::BeginFrame");
    if (imgui_renderer_ != nullptr) {
        imgui_renderer_->NewFrame();
    } else {
        ImGuiIO& io = ImGui::GetIO();
        if (io.DisplaySize.x <= 0.0f || io.DisplaySize.y <= 0.0f) {
            io.DisplaySize = ImVec2(1280.0f, 720.0f);
        }
        if (io.DeltaTime <= 0.0f) {
            io.DeltaTime = 1.0f / 60.0f;
        }
        if (!io.Fonts->IsBuilt()) {
            io.Fonts->Build();
        }
    }
    ImGui::NewFrame();
    ImGuizmo::BeginFrame();
}

void ImGuiManager::EndFrame() {
    GOBOT_PROFILE_ZONE("ImGui::EndFrame");
    if (imgui_renderer_ != nullptr) {
        imgui_renderer_->Render();
    } else {
        ImGui::EndFrame();
    }
}

void ImGuiManager::SetImGuiStyle() {
    ImGuiIO& io = ImGui::GetIO();

    ImGui::StyleColorsDark();

    io.FontGlobalScale = 1.0f;

    ImFontConfig icons_config;
    icons_config.MergeMode   = false;
    icons_config.PixelSnapH  = true;
    icons_config.OversampleH = icons_config.OversampleV = 1;
    icons_config.GlyphMinAdvanceX                       = 4.0f;
    icons_config.SizePixels                             = 12.0f;

    static const ImWchar ranges[] = {
            0x0020,
            0x00FF,
            0x0400,
            0x044F,
            0,
    };

    io.Fonts->AddFontFromMemoryCompressedTTF(RobotoRegular_compressed_data, RobotoRegular_compressed_size, font_size_, &icons_config, ranges);
    AddIconFont();

    io.Fonts->AddFontFromMemoryCompressedTTF(RobotoBold_compressed_data, RobotoBold_compressed_size, font_size_ + 2.0f, &icons_config, ranges);

    io.Fonts->AddFontDefault();
    AddIconFont();

    io.Fonts->TexGlyphPadding = 1;

    ImGuiStyle& style = ImGui::GetStyle();

    style.WindowPadding     = ImVec2(5, 5);
    style.FramePadding      = ImVec2(4, 4);
    style.ItemSpacing       = ImVec2(6, 2);
    style.ItemInnerSpacing  = ImVec2(2, 2);
    style.IndentSpacing     = 6.0f;
    style.TouchExtraPadding = ImVec2(4, 4);

    style.ScrollbarSize = 10;

    style.WindowBorderSize = 0;
    style.ChildBorderSize  = 1;
    style.PopupBorderSize  = 1;
    style.FrameBorderSize  = 0.0f;

    const int rounding_amount = 2;
    style.PopupRounding      = rounding_amount;
    style.WindowRounding     = rounding_amount;
    style.ChildRounding      = 0;
    style.FrameRounding      = rounding_amount;
    style.ScrollbarRounding  = rounding_amount;
    style.GrabRounding       = rounding_amount;
    style.WindowMinSize      = ImVec2(200.0f, 200.0f);
    style.ScaleAllSizes(ui_scale_);

#ifdef IMGUI_HAS_DOCK
    style.TabBorderSize = 1.0f;
    style.TabRounding   = rounding_amount; // + 4;

    if(ImGui::GetIO().ConfigFlags & ImGuiConfigFlags_ViewportsEnable)
    {
        style.WindowRounding              = rounding_amount;
        style.Colors[ImGuiCol_WindowBg].w = 1.0f;
    }
#endif

    ImGuiUtilities::SetTheme(ImGuiUtilities::Theme::Black);
}

void ImGuiManager::AddIconFont() {
    ImGuiIO& io = ImGui::GetIO();

    static const ImWchar icons_ranges[] = { ICON_MIN_MDI, ICON_MAX_MDI, 0 };
    ImFontConfig icons_config;
    // merge in icons from Font Awesome
    icons_config.MergeMode     = true;
    icons_config.PixelSnapH    = true;
    icons_config.GlyphOffset.y = 1.0f;
    icons_config.OversampleH = icons_config.OversampleV = 1;
    icons_config.GlyphMinAdvanceX                       = 4.0f;
    icons_config.SizePixels                             = 12.0f;

    io.Fonts->AddFontFromMemoryCompressedTTF(MaterialDesign_compressed_data, MaterialDesign_compressed_size, font_size_, &icons_config, icons_ranges);
}

float ImGuiManager::DetectUIScale() const {
    if (const char* env_scale = std::getenv("GOBOT_UI_SCALE")) {
        char* end = nullptr;
        const float parsed = std::strtof(env_scale, &end);
        if (end != env_scale && parsed > 0.0f) {
            return std::clamp(parsed, 0.75f, 4.0f);
        }
    }

    auto* window = dynamic_cast<SDLWindow*>(host_window_);
    SDL_Window* sdl_window = window != nullptr ? window->GetSDL2Window() : nullptr;
    if (!sdl_window) {
        return 1.0f;
    }

    float dpi_scale = 1.0f;
    const int display_index = SDL_GetWindowDisplayIndex(sdl_window);
    float ddpi = 0.0f;
    if (display_index >= 0 && SDL_GetDisplayDPI(display_index, &ddpi, nullptr, nullptr) == 0 && ddpi > 0.0f) {
        dpi_scale = ddpi / 96.0f;
    }

    int window_width = 0;
    int window_height = 0;
    int drawable_width = 0;
    int drawable_height = 0;
    SDL_GetWindowSize(sdl_window, &window_width, &window_height);
    SDL_GL_GetDrawableSize(sdl_window, &drawable_width, &drawable_height);
    float framebuffer_scale = 1.0f;
    if (window_width > 0 && window_height > 0 && drawable_width > 0 && drawable_height > 0) {
        framebuffer_scale = std::max(static_cast<float>(drawable_width) / static_cast<float>(window_width),
                                     static_cast<float>(drawable_height) / static_cast<float>(window_height));
    }

    return std::clamp(std::max(dpi_scale, framebuffer_scale), 1.0f, 3.0f);
}

}
