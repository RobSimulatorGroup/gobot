/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdlib>
#include <iostream>
#include <string>

#include <cxxopts.hpp>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/sha256.hpp"
#include "gobot/log.hpp"
#include "gobot/scene/scene_descriptor.hpp"
#include "gobot/scene/scene_initializer.hpp"

namespace {

void ConfigureDiagnosticsToStderrBeforeInit() {
    // Direct both spdlog's global default logger and Gobot's engine logger strictly to stderr
    // before any subsystem initializes, and disable file logging so read-only CLI export never
    // pollutes stdout or writes stray log files under unwritable HOME/CWD environments.
    auto default_stderr_sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
    default_stderr_sink->set_pattern("[%T] [%@]: %v");
    spdlog::set_default_logger(
            std::make_shared<spdlog::logger>("gobot_cli_default", std::move(default_stderr_sink)));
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

struct SceneRuntimeGuard {
    SceneRuntimeGuard() {
        EnsureEngineLogsOnStderr();
        gobot::SceneInitializer::Init();
    }
    ~SceneRuntimeGuard() { gobot::SceneInitializer::Destroy(); }
};

} // namespace

int main(int argc, char** argv) {
    ConfigureDiagnosticsToStderrBeforeInit();

    cxxopts::Options cli(
            "gobot_scene_export",
            "Headless read-only Gobot .jscn scene descriptor & SHA-256 bundle exporter.");
    cli.add_options()
            ("project", "Gobot project root directory (required for res:// paths)",
             cxxopts::value<std::string>()->default_value(""))
            ("scene", "Input .jscn scene path (res://... or filesystem path)",
             cxxopts::value<std::string>())
            ("out", "Output directory for the immutable scene bundle",
             cxxopts::value<std::string>()->default_value(""))
            ("overwrite", "Safely replace an existing Gobot scene bundle directory via temp staging",
             cxxopts::value<bool>()->default_value("false"))
            ("with-mujoco-artifact", "Also compile and bundle self-contained compiled_model.xml + topology",
             cxxopts::value<bool>()->default_value("false"))
            ("allow-f32", "Allow preview export on f32 builds (explicitly flagged allow_f32_preview=true)",
             cxxopts::value<bool>()->default_value("false"))
            ("allow-unresolved-overrides", "Do not fail on unresolved/rejected scene instance overrides",
             cxxopts::value<bool>()->default_value("false"))
            ("fail-on-warnings", "Fail closed if physics compilation emits any warnings",
             cxxopts::value<bool>()->default_value("false"))
            ("print-json", "Print extracted scene_descriptor.v1.json to stdout instead of summary",
             cxxopts::value<bool>()->default_value("false"))
            ("h,help", "Print usage");

    cxxopts::ParseResult args;
    try {
        args = cli.parse(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "Error parsing arguments: " << e.what() << "\n" << cli.help() << std::endl;
        return 2;
    }

    if (args.count("help") > 0) {
        std::cout << cli.help() << std::endl;
        return 0;
    }

    if (args.count("scene") == 0) {
        std::cerr << "Error: --scene is required.\n" << cli.help() << std::endl;
        return 2;
    }

    const std::string project_dir = args["project"].as<std::string>();
    const std::string scene_path = args["scene"].as<std::string>();
    const std::string out_dir = args["out"].as<std::string>();
    const bool print_json = args["print-json"].as<bool>();

    if (out_dir.empty() && !print_json) {
        std::cerr << "Error: specify --out <bundle_dir> or --print-json.\n" << cli.help() << std::endl;
        return 2;
    }

    gobot::ProjectSettings project_settings;
    gobot::ProjectSettings::Scope project_scope(&project_settings);
    if (!project_dir.empty()) {
        if (!project_settings.SetProjectPath(project_dir)) {
            std::cerr << "Error: invalid --project directory '" << project_dir << "'." << std::endl;
            return 2;
        }
    }

    SceneRuntimeGuard runtime_guard;

    gobot::ReadOnlySceneExportOptions options;
    options.require_double_precision = !args["allow-f32"].as<bool>();
    options.fail_on_unresolved_overrides = !args["allow-unresolved-overrides"].as<bool>();
    options.include_compiled_mujoco_artifact = args["with-mujoco-artifact"].as<bool>();
    options.fail_on_compile_warnings = args["fail-on-warnings"].as<bool>();

    const gobot::ReadOnlySceneExportResult extracted =
            gobot::ReadOnlySceneExtractor::LoadAndExtractFromPath(scene_path, options);
    if (!extracted.ok) {
        std::cerr << "Error [" << gobot::ToString(extracted.error_code) << "]: "
                  << extracted.error << std::endl;
        return 1;
    }

    if (!out_dir.empty()) {
        gobot::ReadOnlySceneBundleWriteOptions write_options;
        write_options.overwrite_existing = args["overwrite"].as<bool>();
        std::string write_err;
        if (!gobot::ReadOnlySceneExtractor::WriteBundle(extracted, out_dir, &write_err, write_options)) {
            std::cerr << "Error [io_error]: " << write_err << std::endl;
            return 1;
        }
    }

    if (print_json) {
        std::cout << gobot::ReadOnlySceneExtractor::ToJson(extracted.descriptor).dump(2) << std::endl;
    } else {
        const std::string desc_text =
                gobot::ReadOnlySceneExtractor::ToJson(extracted.descriptor).dump(2) + "\n";
        gobot::Json summary = {
                {"ok", true},
                {"schema_version", extracted.descriptor.schema_version},
                {"build_real_precision", extracted.descriptor.provenance.build_real_precision},
                {"allow_f32_preview", extracted.descriptor.provenance.allow_f32_preview},
                {"source_scene_path", extracted.descriptor.provenance.source_scene_path},
                {"descriptor_sha256", gobot::Sha256Hex(desc_text)},
                {"robot_count", extracted.descriptor.robots.size()},
                {"camera_count", extracted.descriptor.cameras.size()},
                {"loose_collision_shape_count", extracted.descriptor.loose_collision_shapes.size()},
                {"has_compiled_mujoco_artifact", extracted.descriptor.compiled_physics_artifact.has_value()},
                {"output_dir", out_dir},
        };
        std::cout << summary.dump(2) << std::endl;
    }
    return 0;
}
