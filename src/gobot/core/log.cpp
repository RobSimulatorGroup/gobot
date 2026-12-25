/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 2021/4/7
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/log.hpp"

#include <atomic>
#include <cstdlib>
#include <iostream>
#include <system_error>

namespace gobot {
namespace {

std::atomic<int> g_default_console_stream{static_cast<int>(LoggerConsoleStream::Stdout)};
std::atomic<bool> g_file_logging_enabled{true};

std::filesystem::path GetLogFilePath() {
    const char* env_log_dir = std::getenv("GOBOT_LOG_DIR");
    if (env_log_dir != nullptr && *env_log_dir != '\0') {
        std::filesystem::path log_dir = env_log_dir;
        std::error_code error;
        std::filesystem::create_directories(log_dir, error);
        if (!error) {
            return log_dir / "gobot.log";
        }
    }

    const char* home = std::getenv("HOME");
    if (home == nullptr || *home == '\0') {
        return "gobot.log";
    }

    std::filesystem::path log_dir = std::filesystem::path(home) / ".gobot" / "log";
    std::error_code error;
    std::filesystem::create_directories(log_dir, error);
    if (error) {
        return "gobot.log";
    }

    return log_dir / "gobot.log";
}

} // namespace

Logger::Logger() {
  Init();
}

Logger::~Logger() {
  spdlog::shutdown();
}

Logger& Logger::GetInstance() {
    static Logger instance;
    return instance;
}

void Logger::SetDefaultConsoleStream(LoggerConsoleStream stream) {
    g_default_console_stream.store(static_cast<int>(stream), std::memory_order_relaxed);
}

void Logger::SetFileLoggingEnabled(bool enabled) {
    g_file_logging_enabled.store(enabled, std::memory_order_relaxed);
}

void Logger::Init() {
    // initialize spdlog
    std::vector<spdlog::sink_ptr> sink_list;
    spdlog::sink_ptr console_sink;
    if (static_cast<LoggerConsoleStream>(g_default_console_stream.load(std::memory_order_relaxed)) ==
        LoggerConsoleStream::Stderr) {
        console_sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
    } else {
        console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
    }
    console_sink->set_pattern("%^[%T] [%@]: %v%$");
    sink_list.push_back(console_sink);

    if (g_file_logging_enabled.load(std::memory_order_relaxed)) {
        try {
            auto rotating_sink = std::make_shared<spdlog::sinks::rotating_file_sink_mt>(
                GetLogFilePath().string(), 1024 * 1024, 5, false);
            rotating_sink->set_pattern("[%T] [%@] [%l]: %v");
            sink_list.push_back(rotating_sink);
        } catch (const spdlog::spdlog_ex& error) {
            // Emit initialization diagnostics strictly to stderr so machine-readable stdout stays clean.
            std::cerr << "Gobot file logging disabled: " << error.what() << std::endl;
        }
    }
    logger_ = std::make_shared<spdlog::logger>("GOBOT", begin(sink_list), end(sink_list));

    //register it if you need to access it globally
    spdlog::register_logger(logger_);

    // set log level
    logger_->set_level(spdlog::level::trace);
    logger_->flush_on(spdlog::level::err);
}


}
