/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include <cxxopts.hpp>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/log.hpp"
#include "gobot/scene/scene_bundle_workflow.hpp"
#include "gobot/scene/scene_descriptor.hpp"
#include "gobot/scene/scene_initializer.hpp"

namespace {

void ConfigureDiagnosticsToStderrBeforeInit() {
    // Direct both spdlog's global default logger and Gobot's engine logger strictly to stderr
    // before any subsystem initializes, and disable file logging so read-only CLI tooling never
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

void PrintTopLevelHelp() {
    std::cout << "Headless read-only Gobot .jscn scene asset workflow CLI.\n"
              << "\n"
              << "Usage:\n"
              << "  gobot_scene_export info [--json]\n"
              << "  gobot_scene_export [export] --scene <path> (--out <dir> | --print-json) [options]\n"
              << "  gobot_scene_export validate --scene <path> [options]\n"
              << "  gobot_scene_export verify-bundle --bundle <dir> [--against-project <dir>] [options]\n"
              << "  gobot_scene_export batch --catalog <file.json> --mode <validate|export|verify> [options]\n"
              << "  gobot_scene_export diff-bundles --before <dir> --after <dir> [options]\n"
              << "\n"
              << "Exit codes:\n"
              << "  0  Success\n"
              << "  1  Validation, verification, export, or I/O error\n"
              << "  2  CLI argument or catalog schema error\n"
              << "  3  Bundle is stale relative to --against-project scenes or external resources\n"
              << "  4  Breaking semantic diff detected (--fail-on-breaking)\n"
              << "\n"
              << "Run `gobot_scene_export <subcommand> --help` for subcommand options.\n";
}

int RunInfoCommand(int argc, char** argv) {
    cxxopts::Options cli(
            "gobot_scene_export info",
            "Print build precision, MuJoCo support, bundle format versions, and CLI capabilities as JSON.");
    cli.add_options()
            ("json", "Emit machine-readable JSON output (default)",
             cxxopts::value<bool>()->default_value("true"))
            ("h,help", "Print usage");

    cxxopts::ParseResult args;
    try {
        args = cli.parse(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "Error parsing arguments: " << e.what() << "\n" << cli.help() << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::InvalidArguments);
    }

    if (args.count("help") > 0) {
        std::cout << cli.help() << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::Ok);
    }

    if (!args.unmatched().empty()) {
        std::cerr << "Error: unexpected positional argument '" << args.unmatched().front()
                  << "'.\n" << cli.help() << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::InvalidArguments);
    }

    const gobot::SceneWorkflowInfoReport info = gobot::SceneBundleWorkflow::GetWorkflowInfo();
    std::cout << gobot::SceneBundleWorkflow::ToJson(info).dump(2) << std::endl;
    return static_cast<int>(gobot::SceneWorkflowExitCode::Ok);
}

int RunExportCommand(int argc, char** argv) {
    cxxopts::Options cli(
            "gobot_scene_export export",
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
            ("allow-f32", "Legacy compatibility option (no-op: single-build Gobot always exports f64 bundles with allow_f32_preview=false)",
             cxxopts::value<bool>()->default_value("false"))
            ("allow-unresolved-overrides", "Do not fail on unresolved/rejected scene instance overrides",
             cxxopts::value<bool>()->default_value("false"))
            ("fail-on-warnings", "Fail closed if physics compilation emits any warnings",
             cxxopts::value<bool>()->default_value("false"))
            ("require-authored-stable-ids", "Fail closed if any exported entity falls back to PathFallback identity",
             cxxopts::value<bool>()->default_value("false"))
            ("no-initial-self-contact-check", "Skip t=0 robot internal self-contact forward-kinematics preflight",
             cxxopts::value<bool>()->default_value("false"))
            ("initial-self-contact-threshold-m", "Robot internal self-contact penetration warning threshold in meters",
             cxxopts::value<double>()->default_value("0.001"))
            ("fail-on-initial-self-contact", "Fail closed if initial robot self-contact exceeds threshold",
             cxxopts::value<bool>()->default_value("false"))
            ("print-json", "Print extracted scene_descriptor.v1.json to stdout instead of summary",
             cxxopts::value<bool>()->default_value("false"))
            ("h,help", "Print usage");

    cxxopts::ParseResult args;
    try {
        args = cli.parse(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "Error parsing arguments: " << e.what() << "\n" << cli.help() << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::InvalidArguments);
    }

    if (args.count("help") > 0) {
        std::cout << cli.help() << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::Ok);
    }

    if (args.count("scene") == 0) {
        std::cerr << "Error: --scene is required.\n" << cli.help() << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::InvalidArguments);
    }

    const std::string project_dir = args["project"].as<std::string>();
    const std::string scene_path = args["scene"].as<std::string>();
    const std::string out_dir = args["out"].as<std::string>();
    const bool print_json = args["print-json"].as<bool>();

    if (out_dir.empty() && !print_json) {
        std::cerr << "Error: specify --out <bundle_dir> or --print-json.\n" << cli.help() << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::InvalidArguments);
    }

    gobot::ProjectSettings project_settings;
    gobot::ProjectSettings::Scope project_scope(&project_settings);
    if (!project_dir.empty() && !project_settings.SetProjectPath(project_dir)) {
        std::cerr << "Error: invalid --project directory '" << project_dir << "'." << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::InvalidArguments);
    }

    SceneRuntimeGuard runtime_guard;

    gobot::ReadOnlySceneExportOptions options;
    options.require_double_precision = !args["allow-f32"].as<bool>();
    options.fail_on_unresolved_overrides = !args["allow-unresolved-overrides"].as<bool>();
    options.include_compiled_mujoco_artifact = args["with-mujoco-artifact"].as<bool>();
    options.fail_on_compile_warnings = args["fail-on-warnings"].as<bool>();
    options.require_authored_stable_ids = args["require-authored-stable-ids"].as<bool>();
    options.check_initial_self_contacts = !args["no-initial-self-contact-check"].as<bool>();
    options.initial_self_contact_penetration_threshold_m =
            args["initial-self-contact-threshold-m"].as<double>();
    options.fail_on_initial_self_contact = args["fail-on-initial-self-contact"].as<bool>();

    gobot::ReadOnlySceneBundleWriteOptions write_options;
    write_options.overwrite_existing = args["overwrite"].as<bool>();

    const gobot::SceneBundleExportReport report =
            gobot::SceneBundleWorkflow::ExportSceneBundleFromPath(scene_path, out_dir, options, write_options);
    if (!report.ok) {
        std::cerr << "Error [" << gobot::ToString(report.error_code) << "]: "
                  << report.error << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::Error);
    }

    if (print_json) {
        std::cout << gobot::ReadOnlySceneExtractor::ToJson(report.extracted.descriptor).dump(2) << std::endl;
    } else {
        std::cout << gobot::SceneBundleWorkflow::ToJson(report).dump(2) << std::endl;
    }
    return static_cast<int>(gobot::SceneWorkflowExitCode::Ok);
}

int RunValidateCommand(int argc, char** argv) {
    cxxopts::Options cli(
            "gobot_scene_export validate",
            "Zero-write read-only validation and preflight check for a Gobot .jscn scene.");
    cli.add_options()
            ("project", "Gobot project root directory (required for res:// paths)",
             cxxopts::value<std::string>()->default_value(""))
            ("scene", "Input .jscn scene path (res://... or filesystem path)",
             cxxopts::value<std::string>())
            ("with-mujoco-artifact", "Also dry-run MuJoCo physics artifact compilation",
             cxxopts::value<bool>()->default_value("false"))
            ("allow-f32", "Legacy compatibility option (no-op: single-build Gobot always validates in f64)",
             cxxopts::value<bool>()->default_value("false"))
            ("allow-unresolved-overrides", "Do not fail on unresolved/rejected scene instance overrides",
             cxxopts::value<bool>()->default_value("false"))
            ("fail-on-warnings", "Fail closed if physics compilation emits any warnings",
             cxxopts::value<bool>()->default_value("false"))
            ("require-authored-stable-ids", "Fail closed if any exported entity falls back to PathFallback identity",
             cxxopts::value<bool>()->default_value("false"))
            ("no-initial-self-contact-check", "Skip t=0 robot internal self-contact forward-kinematics preflight",
             cxxopts::value<bool>()->default_value("false"))
            ("initial-self-contact-threshold-m", "Robot internal self-contact penetration warning threshold in meters",
             cxxopts::value<double>()->default_value("0.001"))
            ("fail-on-initial-self-contact", "Fail closed if initial robot self-contact exceeds threshold",
             cxxopts::value<bool>()->default_value("false"))
            ("h,help", "Print usage");

    cxxopts::ParseResult args;
    try {
        args = cli.parse(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "Error parsing arguments: " << e.what() << "\n" << cli.help() << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::InvalidArguments);
    }

    if (args.count("help") > 0) {
        std::cout << cli.help() << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::Ok);
    }
    if (args.count("scene") == 0) {
        std::cerr << "Error: --scene is required.\n" << cli.help() << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::InvalidArguments);
    }

    const std::string project_dir = args["project"].as<std::string>();
    const std::string scene_path = args["scene"].as<std::string>();

    gobot::ProjectSettings project_settings;
    gobot::ProjectSettings::Scope project_scope(&project_settings);
    if (!project_dir.empty() && !project_settings.SetProjectPath(project_dir)) {
        std::cerr << "Error: invalid --project directory '" << project_dir << "'." << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::InvalidArguments);
    }

    SceneRuntimeGuard runtime_guard;

    gobot::ReadOnlySceneExportOptions options;
    options.require_double_precision = !args["allow-f32"].as<bool>();
    options.fail_on_unresolved_overrides = !args["allow-unresolved-overrides"].as<bool>();
    options.include_compiled_mujoco_artifact = args["with-mujoco-artifact"].as<bool>();
    options.fail_on_compile_warnings = args["fail-on-warnings"].as<bool>();
    options.require_authored_stable_ids = args["require-authored-stable-ids"].as<bool>();
    options.check_initial_self_contacts = !args["no-initial-self-contact-check"].as<bool>();
    options.initial_self_contact_penetration_threshold_m =
            args["initial-self-contact-threshold-m"].as<double>();
    options.fail_on_initial_self_contact = args["fail-on-initial-self-contact"].as<bool>();

    const gobot::SceneValidationReport report =
            gobot::SceneBundleWorkflow::ValidateSceneFromPath(scene_path, options);
    std::cout << gobot::SceneBundleWorkflow::ToJson(report).dump(2) << std::endl;
    if (!report.ok) {
        std::cerr << "Error [" << gobot::ToString(report.error_code) << "]: "
                  << report.error << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::Error);
    }
    return static_cast<int>(gobot::SceneWorkflowExitCode::Ok);
}

int RunVerifyBundleCommand(int argc, char** argv) {
    cxxopts::Options cli(
            "gobot_scene_export verify-bundle",
            "Verify an exported scene bundle's SHA-256 integrity, schema v1 semantics, precision, and staleness.");
    cli.add_options()
            ("bundle", "Bundle directory to verify",
             cxxopts::value<std::string>())
            ("against-project", "Project root directory for full scene + external resource staleness check",
             cxxopts::value<std::string>()->default_value(""))
            ("scene", "Optional source scene path override when checking --against-project",
             cxxopts::value<std::string>()->default_value(""))
            ("allow-f32", "Allow verifying f32 preview bundles",
             cxxopts::value<bool>()->default_value("false"))
            ("no-sha256", "Skip SHA-256 file verification (debug only)",
             cxxopts::value<bool>()->default_value("false"))
            ("h,help", "Print usage");

    cxxopts::ParseResult args;
    try {
        args = cli.parse(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "Error parsing arguments: " << e.what() << "\n" << cli.help() << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::InvalidArguments);
    }

    if (args.count("help") > 0) {
        std::cout << cli.help() << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::Ok);
    }
    if (args.count("bundle") == 0) {
        std::cerr << "Error: --bundle is required.\n" << cli.help() << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::InvalidArguments);
    }

    EnsureEngineLogsOnStderr();

    gobot::SceneBundleVerifyOptions options;
    options.require_double_precision = !args["allow-f32"].as<bool>();
    options.verify_sha256 = !args["no-sha256"].as<bool>();
    options.against_project_dir = args["against-project"].as<std::string>();
    options.source_scene_override = args["scene"].as<std::string>();

    const gobot::SceneBundleVerifyReport report =
            gobot::SceneBundleWorkflow::VerifySceneBundle(args["bundle"].as<std::string>(), options);
    std::cout << gobot::SceneBundleWorkflow::ToJson(report).dump(2) << std::endl;
    if (!report.ok) {
        std::cerr << "Error [" << report.error_code << "]: " << report.error << std::endl;
        return report.stale
                       ? static_cast<int>(gobot::SceneWorkflowExitCode::StaleBundle)
                       : static_cast<int>(gobot::SceneWorkflowExitCode::Error);
    }
    return static_cast<int>(gobot::SceneWorkflowExitCode::Ok);
}

int RunBatchCommand(int argc, char** argv) {
    cxxopts::Options cli(
            "gobot_scene_export batch",
            "Run isolated multi-scene validate, export, or verify across a gobot_scene_catalog.v1.json.");
    cli.add_options()
            ("catalog", "Path to gobot_scene_catalog.v1.json",
             cxxopts::value<std::string>())
            ("mode", "Batch mode: validate | export | verify",
             cxxopts::value<std::string>()->default_value("validate"))
            ("overwrite", "Safely overwrite existing verified bundles in export mode",
             cxxopts::value<bool>()->default_value("false"))
            ("allow-f32", "Allow verifying historical f32 preview bundles in verify mode (legacy no-op in export/validate: single-build Gobot always uses f64)",
             cxxopts::value<bool>()->default_value("false"))
            ("fail-on-warnings", "Promote physics compile warnings to errors across all catalog scenes",
             cxxopts::value<bool>()->default_value("false"))
            ("require-authored-stable-ids", "Require authored/instance-scoped stable_id on all catalog scenes",
             cxxopts::value<bool>()->default_value("false"))
            ("fail-on-initial-self-contact", "Fail closed if initial robot self-contact exceeds threshold across catalog scenes",
             cxxopts::value<bool>()->default_value("false"))
            ("h,help", "Print usage");

    cxxopts::ParseResult args;
    try {
        args = cli.parse(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "Error parsing arguments: " << e.what() << "\n" << cli.help() << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::InvalidArguments);
    }

    if (args.count("help") > 0) {
        std::cout << cli.help() << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::Ok);
    }
    if (args.count("catalog") == 0) {
        std::cerr << "Error: --catalog is required.\n" << cli.help() << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::InvalidArguments);
    }

    const std::string mode_str = args["mode"].as<std::string>();
    gobot::SceneCatalogBatchOptions options;
    if (mode_str == "validate") {
        options.mode = gobot::SceneCatalogBatchMode::Validate;
    } else if (mode_str == "export") {
        options.mode = gobot::SceneCatalogBatchMode::Export;
    } else if (mode_str == "verify") {
        options.mode = gobot::SceneCatalogBatchMode::Verify;
    } else {
        std::cerr << "Error: unsupported --mode '" << mode_str
                  << "' (expected validate, export, or verify)." << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::InvalidArguments);
    }
    options.overwrite_existing = args["overwrite"].as<bool>();
    options.allow_f32_override = args["allow-f32"].as<bool>();
    options.fail_on_warnings_override = args["fail-on-warnings"].as<bool>();
    options.require_authored_stable_ids_override = args["require-authored-stable-ids"].as<bool>();
    options.fail_on_initial_self_contact_override = args["fail-on-initial-self-contact"].as<bool>();

    SceneRuntimeGuard runtime_guard;

    const gobot::SceneCatalogBatchReport report =
            gobot::SceneBundleWorkflow::RunSceneCatalogBatch(args["catalog"].as<std::string>(), options);
    std::cout << gobot::SceneBundleWorkflow::ToJson(report).dump(2) << std::endl;
    if (!report.ok) {
        std::cerr << "Error [" << report.error_code << "]: " << report.error << std::endl;
        if (report.catalog_error) {
            return static_cast<int>(gobot::SceneWorkflowExitCode::InvalidArguments);
        }
        if (report.failed_count == 0 && report.stale_count > 0) {
            return static_cast<int>(gobot::SceneWorkflowExitCode::StaleBundle);
        }
        return static_cast<int>(gobot::SceneWorkflowExitCode::Error);
    }
    return static_cast<int>(gobot::SceneWorkflowExitCode::Ok);
}

int RunDiffBundlesCommand(int argc, char** argv) {
    cxxopts::Options cli(
            "gobot_scene_export diff-bundles",
            "Instance-scoped stable_id semantic diff between two verified Gobot scene bundles.");
    cli.add_options()
            ("before", "Baseline bundle directory",
             cxxopts::value<std::string>())
            ("after", "Updated bundle directory",
             cxxopts::value<std::string>())
            ("allow-f32", "Allow diffing f32 preview bundles",
             cxxopts::value<bool>()->default_value("false"))
            ("pos-tol-m", "Position change tolerance in meters",
             cxxopts::value<double>()->default_value("1e-6"))
            ("angle-tol-deg", "Orientation/angle change tolerance in degrees",
             cxxopts::value<double>()->default_value("1e-4"))
            ("mass-tol-kg", "Mass change tolerance in kilograms",
             cxxopts::value<double>()->default_value("1e-6"))
            ("param-tol", "Numeric parameter tolerance",
             cxxopts::value<double>()->default_value("1e-9"))
            ("fail-on-breaking", "Return exit code 4 when breaking semantic changes are detected",
             cxxopts::value<bool>()->default_value("false"))
            ("h,help", "Print usage");

    cxxopts::ParseResult args;
    try {
        args = cli.parse(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "Error parsing arguments: " << e.what() << "\n" << cli.help() << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::InvalidArguments);
    }

    if (args.count("help") > 0) {
        std::cout << cli.help() << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::Ok);
    }
    if (args.count("before") == 0 || args.count("after") == 0) {
        std::cerr << "Error: --before and --after are required.\n" << cli.help() << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::InvalidArguments);
    }

    EnsureEngineLogsOnStderr();

    gobot::SceneBundleDiffOptions options;
    options.require_double_precision = !args["allow-f32"].as<bool>();
    options.position_tolerance_m = args["pos-tol-m"].as<double>();
    options.angle_tolerance_deg = args["angle-tol-deg"].as<double>();
    options.mass_tolerance_kg = args["mass-tol-kg"].as<double>();
    options.param_tolerance = args["param-tol"].as<double>();

    const gobot::SceneBundleDiffReport report = gobot::SceneBundleWorkflow::DiffSceneBundles(
            args["before"].as<std::string>(), args["after"].as<std::string>(), options);
    std::cout << gobot::SceneBundleWorkflow::ToJson(report).dump(2) << std::endl;
    if (!report.ok) {
        std::cerr << "Error [" << report.error_code << "]: " << report.error << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::Error);
    }
    if (args["fail-on-breaking"].as<bool>() && report.has_breaking_changes) {
        std::cerr << "Error [breaking_diff]: " << report.breaking_change_count
                  << " breaking semantic change(s) detected." << std::endl;
        return static_cast<int>(gobot::SceneWorkflowExitCode::BreakingDiff);
    }
    return static_cast<int>(gobot::SceneWorkflowExitCode::Ok);
}

} // namespace

int main(int argc, char** argv) {
    ConfigureDiagnosticsToStderrBeforeInit();

    if (argc >= 2) {
        const std::string_view cmd(argv[1]);
        if (cmd == "-h" || cmd == "--help") {
            PrintTopLevelHelp();
            return static_cast<int>(gobot::SceneWorkflowExitCode::Ok);
        }
        if (cmd == "info" || cmd == "export" || cmd == "validate" || cmd == "verify-bundle" ||
            cmd == "batch" || cmd == "diff-bundles") {
            std::vector<char*> sub_argv;
            sub_argv.reserve(static_cast<std::size_t>(argc - 1));
            sub_argv.push_back(argv[0]);
            for (int i = 2; i < argc; ++i) {
                sub_argv.push_back(argv[i]);
            }
            const int sub_argc = static_cast<int>(sub_argv.size());
            if (cmd == "info") return RunInfoCommand(sub_argc, sub_argv.data());
            if (cmd == "export") return RunExportCommand(sub_argc, sub_argv.data());
            if (cmd == "validate") return RunValidateCommand(sub_argc, sub_argv.data());
            if (cmd == "verify-bundle") return RunVerifyBundleCommand(sub_argc, sub_argv.data());
            if (cmd == "batch") return RunBatchCommand(sub_argc, sub_argv.data());
            if (cmd == "diff-bundles") return RunDiffBundlesCommand(sub_argc, sub_argv.data());
        }
    }

    // S4.2 backward-compatible default mode: `gobot_scene_export --project ... --scene ... --out ...`.
    return RunExportCommand(argc, argv);
}
