from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.fspath(ROOT / "python"))

from gobot_cli import scene_export as cli


def test_import_does_not_load_gobot_package() -> None:
    assert "gobot" not in sys.modules
    assert "gobot._core" not in sys.modules


def test_ld_library_path_prepends_libpython_without_empty_entries_or_parent_mutation() -> None:
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        py_lib_dir = root / "pylib"
        user_dir_a = root / "user_a"
        user_dir_b = root / "user_b"
        for d in (py_lib_dir, user_dir_a, user_dir_b):
            d.mkdir()
        fake_libpython = py_lib_dir / "libpython3.13.so.1.0"
        fake_libpython.write_bytes(b"")

        # 1. Existing LD_LIBRARY_PATH and LD_PRELOAD with leading, trailing, duplicate, and empty items.
        original_env = {
            "PATH": "/usr/bin",
            "LD_LIBRARY_PATH": f":{user_dir_a}::{user_dir_b}:{py_lib_dir}:",
            "LD_PRELOAD": ":/user/libhook.so::",
        }
        snapshot = dict(original_env)
        with patch.object(
            cli._editor_cli,
            "_find_current_python_library",
            return_value=os.fspath(fake_libpython),
        ):
            child_env = cli._with_scene_export_environment(base_env=original_env)

        assert original_env == snapshot
        entries = child_env["LD_LIBRARY_PATH"].split(os.pathsep)
        assert all(entries), f"empty LD_LIBRARY_PATH entry found: {entries!r}"
        assert entries == [
            os.fspath(py_lib_dir.resolve()),
            os.fspath(user_dir_a),
            os.fspath(user_dir_b),
        ]
        preload_entries = child_env["LD_PRELOAD"].split(os.pathsep)
        assert all(preload_entries), f"empty LD_PRELOAD entry found: {preload_entries!r}"
        assert preload_entries == [
            os.fspath(fake_libpython.resolve()),
            "/user/libhook.so",
        ]

        # 2. Empty or colon-only LD_LIBRARY_PATH / LD_PRELOAD never leaves trailing colons.
        with patch.object(
            cli._editor_cli,
            "_find_current_python_library",
            return_value=os.fspath(fake_libpython),
        ):
            child_only_colons = cli._with_scene_export_environment(
                base_env={"LD_LIBRARY_PATH": ":::", "LD_PRELOAD": ":::"}
            )
            child_unset = cli._with_scene_export_environment(base_env={})

        assert child_only_colons["LD_LIBRARY_PATH"] == os.fspath(py_lib_dir.resolve())
        assert child_only_colons["LD_PRELOAD"] == os.fspath(fake_libpython.resolve())
        assert child_unset["LD_LIBRARY_PATH"] == os.fspath(py_lib_dir.resolve())
        assert child_unset["LD_PRELOAD"] == os.fspath(fake_libpython.resolve())


def test_python_library_override_and_sysconfig_fallback() -> None:
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        override_dir = root / "override_lib"
        override_dir.mkdir()
        override_file = override_dir / "libpython3.13.so.1.0"
        override_file.write_bytes(b"")

        env_from_file = cli._with_scene_export_environment(
            base_env={cli.PYTHON_LIBRARY_ENV: os.fspath(override_file)}
        )
        assert env_from_file["LD_LIBRARY_PATH"] == os.fspath(override_dir.resolve())
        assert env_from_file["LD_PRELOAD"] == os.fspath(override_file.resolve())

        env_from_dir = cli._with_scene_export_environment(
            base_env={cli.PYTHON_LIBRARY_ENV: os.fspath(override_dir)}
        )
        assert env_from_dir["LD_LIBRARY_PATH"] == os.fspath(override_dir.resolve())
        if override_file.name in cli._editor_cli._libpython_names():
            assert env_from_dir["LD_PRELOAD"] == os.fspath(override_file.resolve())

        try:
            cli._with_scene_export_environment(
                base_env={cli.PYTHON_LIBRARY_ENV: os.fspath(root / "missing.so")}
            )
        except RuntimeError as error:
            assert cli.PYTHON_LIBRARY_ENV in str(error)
        else:
            raise AssertionError("expected RuntimeError for missing GOBOT_PYTHON_LIBRARY")

        # Fallback to sysconfig LIBDIR when _find_current_python_library cannot locate a file.
        sysconfig_dir = root / "sysconfig_lib"
        sysconfig_dir.mkdir()
        with (
            patch.object(
                cli._editor_cli,
                "_find_current_python_library",
                side_effect=RuntimeError("not found"),
            ),
            patch.object(
                cli.sysconfig,
                "get_config_var",
                side_effect=lambda key: os.fspath(sysconfig_dir) if key == "LIBDIR" else None,
            ),
        ):
            fallback_env = cli._with_scene_export_environment(base_env={})
        assert fallback_env["LD_LIBRARY_PATH"] == os.fspath(sysconfig_dir.resolve())


def test_executable_resolution_and_execvpe_pass_through_without_banners() -> None:
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        fake_bin = root / "gobot_scene_export"
        fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)

        expected_env = {"LD_LIBRARY_PATH": "/python/lib"}
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with (
            patch.dict(
                os.environ,
                {cli.SCENE_EXPORT_EXECUTABLE_ENV: os.fspath(fake_bin)},
                clear=False,
            ),
            patch.object(cli, "_with_scene_export_environment", return_value=expected_env),
            patch.object(cli.os, "execvpe", side_effect=SystemExit(0)) as execute,
            redirect_stdout(stdout_buf),
            redirect_stderr(stderr_buf),
        ):
            try:
                cli.main(["info", "--json"])
            except SystemExit as exc:
                assert exc.code == 0
            else:
                raise AssertionError("main did not exec native executable")

        execute.assert_called_once_with(
            os.fspath(fake_bin.resolve()),
            [os.fspath(fake_bin.resolve()), "info", "--json"],
            expected_env,
        )
        assert stdout_buf.getvalue() == ""
        assert stderr_buf.getvalue() == ""

        # Missing executable override fails cleanly with exit 127 and error on stderr only.
        stdout_err = io.StringIO()
        stderr_err = io.StringIO()
        with (
            patch.dict(
                os.environ,
                {cli.SCENE_EXPORT_EXECUTABLE_ENV: os.fspath(root / "does_not_exist")},
                clear=False,
            ),
            redirect_stdout(stdout_err),
            redirect_stderr(stderr_err),
        ):
            rc = cli.main(["info"])
        assert rc == 127
        assert stdout_err.getvalue() == ""
        assert cli.SCENE_EXPORT_EXECUTABLE_ENV in stderr_err.getvalue()


def test_subprocess_preserves_exit_codes_stdout_and_stderr() -> None:
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        stub = root / "stub_scene_export"
        stub.write_text(
            "#!/bin/sh\n"
            "code=$1\n"
            "shift\n"
            "printf '{\"args\":\"%s\",\"ld\":\"%s\",\"preload\":\"%s\"}\\n' \"$*\" \"$LD_LIBRARY_PATH\" \"$LD_PRELOAD\"\n"
            "printf 'diag-msg\\n' >&2\n"
            "exit \"$code\"\n",
            encoding="utf-8",
        )
        stub.chmod(0o755)

        real_libpython = Path(cli._editor_cli._find_current_python_library()).resolve()
        real_lib_dir = real_libpython.parent

        for expected_code in (0, 1, 2, 3, 4):
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PYTHONPATH": os.fspath(ROOT / "python"),
                cli.SCENE_EXPORT_EXECUTABLE_ENV: os.fspath(stub),
                cli.PYTHON_LIBRARY_ENV: os.fspath(real_libpython),
                "LD_LIBRARY_PATH": ":/existing/lib:",
            }
            proc = subprocess.run(
                [sys.executable, "-S", "-m", "gobot_cli.scene_export", str(expected_code), "--flag"],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            assert proc.returncode == expected_code
            payload = json.loads(proc.stdout)
            assert payload["args"] == "--flag"
            assert payload["ld"] == f"{real_lib_dir}{os.pathsep}/existing/lib"
            assert payload["preload"] == os.fspath(real_libpython)
            assert proc.stderr == "diag-msg\n"


def test_live_native_binary_info_if_configured() -> None:
    native_bin = os.environ.get("GOBOT_SCENE_EXPORT_BIN")
    if not native_bin or not Path(native_bin).is_file():
        return
    env = os.environ.copy()
    env["PYTHONPATH"] = os.fspath(ROOT / "python")
    env[cli.SCENE_EXPORT_EXECUTABLE_ENV] = native_bin
    proc = subprocess.run(
        [sys.executable, "-S", "-m", "gobot_cli.scene_export", "info", "--json"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    doc = json.loads(proc.stdout)
    assert doc["ok"] is True
    assert doc["schema_version"] == 1
    assert doc["bundle_format_version"] == 1
    assert doc["build_real_precision"] == "f64"
    assert doc["is_double_precision_build"] is True
    assert doc["real_t_bytes"] == 8
    assert isinstance(doc["mujoco_enabled"], bool)
    assert doc["capabilities"]["strict_f64_export"] is True
    assert doc["capabilities"]["strict_f64_validate"] is True
    assert doc["capabilities"]["f32_preview_export"] is False
    assert doc["capabilities"]["f32_preview_validate"] is False
    assert doc["capabilities"]["verify_bundle"] is True
    assert doc["capabilities"]["verify_f64_bundle"] is True
    assert doc["capabilities"]["diff_bundles"] is True
    assert doc["capabilities"]["diff_f64_bundle"] is True

    # Legacy --allow-f32 on export & validate remains accepted while always producing f64 bundles.
    cartpole_project = ROOT / "examples" / "cartpole"
    if (cartpole_project / "cartpole.jscn").is_file():
        with tempfile.TemporaryDirectory() as temp:
            bundle_dir = Path(temp) / "cartpole_allow_f32_bundle"
            export_proc = subprocess.run(
                [
                    sys.executable,
                    "-S",
                    "-m",
                    "gobot_cli.scene_export",
                    "export",
                    "--project",
                    os.fspath(cartpole_project),
                    "--scene",
                    "res://cartpole.jscn",
                    "--out",
                    os.fspath(bundle_dir),
                    "--allow-f32",
                ],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            assert export_proc.returncode == 0, export_proc.stderr
            export_doc = json.loads(export_proc.stdout)
            assert export_doc["ok"] is True
            assert export_doc["build_real_precision"] == "f64"
            assert export_doc["allow_f32_preview"] is False

            manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
            assert manifest["build_real_precision"] == "f64"
            assert manifest["allow_f32_preview"] is False

            verify_proc = subprocess.run(
                [
                    sys.executable,
                    "-S",
                    "-m",
                    "gobot_cli.scene_export",
                    "verify-bundle",
                    "--bundle",
                    os.fspath(bundle_dir),
                    "--against-project",
                    os.fspath(cartpole_project),
                ],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            assert verify_proc.returncode == 0, verify_proc.stderr
            verify_doc = json.loads(verify_proc.stdout)
            assert verify_doc["ok"] is True
            assert verify_doc["build_real_precision"] == "f64"
            assert verify_doc["allow_f32_preview"] is False

            validate_proc = subprocess.run(
                [
                    sys.executable,
                    "-S",
                    "-m",
                    "gobot_cli.scene_export",
                    "validate",
                    "--project",
                    os.fspath(cartpole_project),
                    "--scene",
                    "res://cartpole.jscn",
                    "--allow-f32",
                ],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            assert validate_proc.returncode == 0, validate_proc.stderr
            validate_doc = json.loads(validate_proc.stdout)
            assert validate_doc["ok"] is True
            assert validate_doc["build_real_precision"] == "f64"
            assert validate_doc["allow_f32_preview"] is False


def main() -> None:
    test_import_does_not_load_gobot_package()
    test_ld_library_path_prepends_libpython_without_empty_entries_or_parent_mutation()
    test_python_library_override_and_sysconfig_fallback()
    test_executable_resolution_and_execvpe_pass_through_without_banners()
    test_subprocess_preserves_exit_codes_stdout_and_stderr()
    test_live_native_binary_info_if_configured()


if __name__ == "__main__":
    main()
