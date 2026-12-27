/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-10
 * SPDX-License-Identifier: Apache-2.0
 */


#include "gobot/editor/imgui/console_panel.hpp"

#include <algorithm>
#include <sstream>
#include <utility>

#include "gobot/editor/imgui/imgui_utilities.hpp"
#include "imgui_extension/icon_fonts/icons_material_design_icons.h"

#include "imgui.h"
#include "imgui_stdlib.h"

namespace gobot {

ConsoleMessage::ConsoleMessage(const std::string& message, Level level, std::string  source, int thread_id)
        : message_(message)
        , level_(level)
        , source_(std::move(source))
        , thread_id_(thread_id)
        , message_id_(std::hash<std::string>()(message))
{
}

void ConsoleMessage::OnImGUIRender()
{
    if(ConsolePanel::s_message_buffer_render_filter & level_) {
        ImGuiUtilities::ScopedID((int)message_id_);
        ImGui::PushStyleColor(ImGuiCol_Text, GetRenderColor(level_));
        auto levelIcon = GetLevelIcon(level_);
        ImGui::TextUnformatted(levelIcon);
        ImGui::PopStyleColor();
        ImGui::SameLine();
        ImGui::TextUnformatted(message_.c_str());

        if(ImGui::IsItemHovered())
        {
            ImGui::SetTooltip("%s", source_.c_str());
        }

        if(count_ > 1)
        {
            ImGui::SameLine(ImGui::GetContentRegionAvail().x -
                            (count_ > 99 ? ImGui::GetFontSize() * 1.7f : ImGui::GetFontSize() * 1.5f));
            ImGui::Text("%d", count_);
        }
    }
}

const char* ConsoleMessage::GetLevelIcon(Level level)
{
    switch(level) {
        case ConsoleMessage::Level::Trace:
            return ICON_MDI_MESSAGE_TEXT;
        case ConsoleMessage::Level::Info:
            return ICON_MDI_INFORMATION;
        case ConsoleMessage::Level::Debug:
            return ICON_MDI_BUG;
        case ConsoleMessage::Level::Warn:
            return ICON_MDI_ALERT;
        case ConsoleMessage::Level::Error:
            return ICON_MDI_CLOSE_OCTAGON;
        case ConsoleMessage::Level::Critical:
            return ICON_MDI_ALERT_OCTAGRAM;
        default:
            return "Unknown name";
    }
}

const char* ConsoleMessage::GetLevelName(Level level)
{
    switch(level) {
        case ConsoleMessage::Level::Trace:
            return ICON_MDI_MESSAGE_TEXT " Trace";
        case ConsoleMessage::Level::Info:
            return ICON_MDI_INFORMATION " Info";
        case ConsoleMessage::Level::Debug:
            return ICON_MDI_BUG " Debug";
        case ConsoleMessage::Level::Warn:
            return ICON_MDI_ALERT " Warning";
        case ConsoleMessage::Level::Error:
            return ICON_MDI_CLOSE_OCTAGON " Error";
        case ConsoleMessage::Level::Critical:
            return ICON_MDI_ALERT_OCTAGRAM " Critical";
        default:
            return "Unknown name";
    }
}

Color ConsoleMessage::GetRenderColor(Level level)
{
    switch(level) {
        case ConsoleMessage::Level::Trace:
            return { 0.75f, 0.75f, 0.75f, 1.00f }; // Gray
        case ConsoleMessage::Level::Info:
            return { 0.40f, 0.70f, 1.00f, 1.00f }; // Blue
        case ConsoleMessage::Level::Debug:
            return { 0.00f, 0.50f, 0.50f, 1.00f }; // Cyan
        case ConsoleMessage::Level::Warn:
            return { 1.00f, 1.00f, 0.00f, 1.00f }; // Yellow
        case ConsoleMessage::Level::Error:
            return { 1.00f, 0.25f, 0.25f, 1.00f }; // Red
        case ConsoleMessage::Level::Critical:
            return { 0.6f, 0.2f, 0.8f, 1.00f }; // Purple
        default:
            return { 1.00f, 1.00f, 1.00f, 1.00f };
    }
}

uint32_t ConsolePanel::s_message_buffer_render_filter = 0;
uint16_t ConsolePanel::s_message_buffer_capacity = 200;
uint16_t ConsolePanel::s_message_buffer_size = 0;
uint16_t ConsolePanel::s_message_buffer_begin = 0;
std::vector<Ref<ConsoleMessage>> ConsolePanel::s_message_buffer = std::vector<Ref<ConsoleMessage>>(200);
bool ConsolePanel::s_allow_scrolling_to_bottom = true;
bool ConsolePanel::s_request_scroll_to_bottom = false;

ConsolePanel::ConsolePanel()
{
    SetName("ConsolePanel");
    SetImGuiWindow(ICON_MDI_VIEW_LIST " Console", "console");
    SetImGuiWindowFlag(ImGuiWindowFlags_NoCollapse);
    SetImGuiWindowSize(Vector2f(640, 480), ImGuiCond_FirstUseEver);

    s_message_buffer_render_filter = ConsoleMessage::Level::Trace |
                                     ConsoleMessage::Level::Info |
                                     ConsoleMessage::Level::Debug |
                                     ConsoleMessage::Warn |
                                     ConsoleMessage::Error |
                                     ConsoleMessage::Critical;
}

void ConsolePanel::AddMessage(const Ref<ConsoleMessage>& message)
{
    if(message->level_ == 0)
        return;

    auto messageStart = s_message_buffer.begin() + s_message_buffer_begin;
    // If contains old message here
    if(*messageStart) {
        for(auto messIt = messageStart; messIt != s_message_buffer.end(); messIt++) {
            if(message->GetMessageID() == (*messIt)->GetMessageID()) {
                (*messIt)->IncreaseCount();
                return;
            }
        }
    }

    // Skipped first messages in vector
    if(s_message_buffer_begin != 0) {
        for(auto messIt = s_message_buffer.begin(); messIt != messageStart; messIt++) {
            if(*messIt) {
                if(message->GetMessageID() == (*messIt)->GetMessageID()) {
                    (*messIt)->IncreaseCount();
                    return;
                }
            }
        }
    }

    *(s_message_buffer.begin() + s_message_buffer_begin) = message;
    if(++s_message_buffer_begin == s_message_buffer_capacity)
        s_message_buffer_begin = 0;
    if(s_message_buffer_size < s_message_buffer_capacity)
        s_message_buffer_size++;

    if(s_allow_scrolling_to_bottom)
        s_request_scroll_to_bottom = true;
}

void ConsolePanel::Flush()
{
    for(auto message = s_message_buffer.begin(); message != s_message_buffer.end(); message++)
        (*message) = nullptr;
    s_message_buffer_begin = 0;
    s_message_buffer_size = 0;
    s_request_scroll_to_bottom = false;
}

void ConsolePanel::OnImGuiContent()
{
    ImGuiRenderHeader();
    ImGui::Separator();
    ImGuiRenderMessages();
}

void ConsolePanel::ImGuiRenderHeader()
{
    ImGuiStyle& style = ImGui::GetStyle();
    // Button for advanced settings
    {
        ImGuiUtilities::ScopedColor button_color(ImGuiCol_Button, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
        if(ImGui::Button(ICON_MDI_COGS))
            ImGui::OpenPopup("SettingsPopup");
    }
    if(ImGui::BeginPopup("SettingsPopup")) {
        // Checkbox for scrolling lock
        ImGui::Checkbox("Scroll to bottom", &s_allow_scrolling_to_bottom);
        ImGui::Checkbox("Wrap long lines", &wrap_lines_);

        ImGui::EndPopup();
    }

    ImGui::SameLine();
    ImGui::TextUnformatted(ICON_MDI_MAGNIFY);
    ImGui::SameLine();

    float spacing                   = ImGui::GetStyle().ItemSpacing.x;
    ImGui::GetStyle().ItemSpacing.x = 2;
    float levelButtonWidth          = (ImGui::CalcTextSize(ConsoleMessage::GetLevelIcon(ConsoleMessage::Level::Debug)) + ImGui::GetStyle().FramePadding * 2.0f).x;
    float levelButtonWidths         = (levelButtonWidth + ImGui::GetStyle().ItemSpacing.x) * 6;

    {
        ImGuiUtilities::ScopedFont boldFont(ImGui::GetIO().Fonts->Fonts[1]);
        ImGuiUtilities::ScopedStyle frameBorder(ImGuiStyleVar_FrameBorderSize, 0.0f);
        ImGuiUtilities::ScopedColor frameColor(ImGuiCol_FrameBg, IM_COL32(0, 0, 0, 0));
        filter_.Draw("###ConsoleFilter", ImGui::GetContentRegionAvail().x - (levelButtonWidths));
        ImGuiUtilities::DrawItemActivityOutline(2.0f, false);
    }

    ImGui::SameLine(); // ImGui::GetWindowWidth() - levelButtonWidths);

    for(int i = 0; i < 6; i++) {
        ImGuiUtilities::ScopedColor buttonColor(ImGuiCol_Button, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
        ImGui::SameLine();
        auto level = ConsoleMessage::Level(std::pow(2, i));

        bool level_enabled = s_message_buffer_render_filter & level;
        if(level_enabled)
            ImGui::PushStyleColor(ImGuiCol_Text, ConsoleMessage::GetRenderColor(level));
        else
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.5f, 0.5, 0.5f, 0.5f));

        if(ImGui::Button(ConsoleMessage::GetLevelIcon(level))) {
            s_message_buffer_render_filter ^= level;
        }

        if(ImGui::IsItemHovered()) {
            ImGui::SetTooltip("%s", ConsoleMessage::GetLevelName(level));
        }
        ImGui::PopStyleColor();
    }

    ImGui::GetStyle().ItemSpacing.x = spacing;

    if(!filter_.IsActive()) {
        ImGui::SameLine();
        ImGuiUtilities::ScopedFont boldFont(ImGui::GetIO().Fonts->Fonts[1]);
        ImGui::SetCursorPosX(ImGui::GetFontSize() * 4.0f);
        ImGuiUtilities::ScopedStyle padding(ImGuiStyleVar_FramePadding, ImVec2(0.0f, ImGui::GetStyle().FramePadding.y));
        ImGui::TextUnformatted("Search...");
    }
}

void ConsolePanel::ImGuiRenderMessages()
{
    visible_message_text_ = BuildVisibleMessagesText();

    if (wrap_lines_) {
        ImGui::BeginChild("##ConsoleWrappedRegion", ImVec2(-FLT_MIN, -FLT_MIN), false,
                          ImGuiWindowFlags_None);
        auto render_message_row = [&](const Ref<ConsoleMessage>& message, int idx) {
            if (!message || !(s_message_buffer_render_filter & message->level_)) {
                return;
            }
            if (filter_.IsActive() && !filter_.PassFilter(message->message_.c_str())) {
                return;
            }
            ImGui::PushID(idx);
            ImGui::PushStyleColor(ImGuiCol_Text, ConsoleMessage::GetRenderColor(message->level_));
            ImGui::TextUnformatted(ConsoleMessage::GetLevelIcon(message->level_));
            ImGui::PopStyleColor();
            ImGui::SameLine();

            std::string display_text = message->message_;
            while (!display_text.empty() &&
                   (display_text.back() == '\n' || display_text.back() == '\r')) {
                display_text.pop_back();
            }
            if (message->count_ > 1) {
                display_text += " (" + std::to_string(message->count_) + ")";
            }
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextUnformatted(display_text.c_str());
            ImGui::PopTextWrapPos();
            if (ImGui::IsItemHovered() && !message->source_.empty()) {
                ImGui::SetTooltip("%s", message->source_.c_str());
            }
            ImGui::PopID();
        };

        int row_idx = 0;
        auto messageStart = s_message_buffer.begin() + s_message_buffer_begin;
        if (*messageStart) {
            for (auto it = messageStart; it != s_message_buffer.end(); ++it) {
                render_message_row(*it, row_idx++);
            }
        }
        if (s_message_buffer_begin != 0) {
            for (auto it = s_message_buffer.begin(); it != messageStart; ++it) {
                render_message_row(*it, row_idx++);
            }
        }
        if (s_request_scroll_to_bottom) {
            ImGui::SetScrollHereY(1.0f);
            s_request_scroll_to_bottom = false;
        }
        if (ImGui::BeginPopupContextWindow("ConsoleMessagesContextMenu",
                                            ImGuiPopupFlags_MouseButtonRight)) {
            if (ImGui::MenuItem("Copy visible messages")) {
                ImGui::SetClipboardText(visible_message_text_.c_str());
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Clear console")) {
                Flush();
                visible_message_text_.clear();
            }
            ImGui::EndPopup();
        }
        ImGui::EndChild();
        return;
    }

    ImGuiUtilities::ScopedColor frame_color(ImGuiCol_FrameBg, ImGui::GetStyleColorVec4(ImGuiCol_ChildBg));
    ImGuiUtilities::ScopedColor selection_color(ImGuiCol_TextSelectedBg, ImVec4(0.18f, 0.47f, 0.90f, 0.70f));
    ImGuiUtilities::ScopedStyle frame_border(ImGuiStyleVar_FrameBorderSize, 0.0f);
    ImGuiUtilities::ScopedStyle frame_padding(ImGuiStyleVar_FramePadding, ImVec2(0.0f, 0.0f));
    ImGui::InputTextMultiline("##ConsoleMessagesText",
                              &visible_message_text_,
                              ImVec2(-FLT_MIN, -FLT_MIN),
                              ImGuiInputTextFlags_ReadOnly |
                              ImGuiInputTextFlags_NoUndoRedo);
    if(s_request_scroll_to_bottom) {
        s_request_scroll_to_bottom = false;
    }

    RenderMessagesContextMenu();
}

void ConsolePanel::RenderMessagesContextMenu()
{
    if(ImGui::BeginPopupContextItem("ConsoleMessagesContextMenu", ImGuiPopupFlags_MouseButtonRight)) {
        if(ImGui::MenuItem("Copy visible messages")) {
            ImGui::SetClipboardText(visible_message_text_.c_str());
        }
        ImGui::Separator();
        if(ImGui::MenuItem("Clear console")) {
            Flush();
            visible_message_text_.clear();
        }
        ImGui::EndPopup();
    }
}

std::string ConsolePanel::BuildVisibleMessagesText() const
{
    std::ostringstream output;
    auto append_message = [&](const Ref<ConsoleMessage>& message) {
        if(!message || !(s_message_buffer_render_filter & message->level_)) {
            return;
        }
        if(filter_.IsActive() && !filter_.PassFilter(message->message_.c_str())) {
            return;
        }
        std::string message_text = message->message_;
        while(!message_text.empty() && (message_text.back() == '\n' || message_text.back() == '\r')) {
            message_text.pop_back();
        }
        output << message_text;
        if(message->count_ > 1) {
            output << " (" << message->count_ << ")";
        }
        output << '\n';
    };

    auto messageStart = s_message_buffer.begin() + s_message_buffer_begin;
    if(*messageStart) {
        for(auto message = messageStart; message != s_message_buffer.end(); message++) {
            append_message(*message);
        }
    }

    if(s_message_buffer_begin != 0) {
        for(auto message = s_message_buffer.begin(); message != messageStart; message++) {
            append_message(*message);
        }
    }

    return output.str();
}

}
