from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


def _unexpected_backend_hook(*args: object, **kwargs: object) -> None:
    raise AssertionError("unpatched scikit-build-core hook was called")


# scikit-build-core is a PEP 517 build requirement, not a Gobot runtime
# dependency. Native CMake tests exercise this wrapper without installing a
# Python build frontend, so provide just the delegation surface under test.
_backend_stub = SimpleNamespace(
    build_editable=_unexpected_backend_hook,
    build_sdist=_unexpected_backend_hook,
    build_wheel=_unexpected_backend_hook,
    get_requires_for_build_editable=_unexpected_backend_hook,
    get_requires_for_build_sdist=_unexpected_backend_hook,
    get_requires_for_build_wheel=_unexpected_backend_hook,
    prepare_metadata_for_build_editable=_unexpected_backend_hook,
    prepare_metadata_for_build_wheel=_unexpected_backend_hook,
)
_scikit_build_core_stub = ModuleType("scikit_build_core")
_scikit_build_core_stub.build = _backend_stub  # type: ignore[attr-defined]
with patch.dict(sys.modules, {"scikit_build_core": _scikit_build_core_stub}):
    import gobot_build_backend as backend


def test_python_build_defaults_enable_complete_native_runtime() -> None:
    pyproject = (backend.ROOT / "pyproject.toml").read_text(encoding="utf-8")
    project = tomllib.loads(pyproject)["project"]

    assert 'build-backend = "gobot_build_backend"' in pyproject
    assert 'backend-path = ["."]' in pyproject
    for define in (
        "GOB_BUILD_ASSIMP",
        "GOB_BUILD_COAL",
        "GOB_BUILD_MUJOCO",
        "GOB_BUILD_SUPERDEX",
        "GOB_BUILD_EGL",
        "GOB_BUILD_LUISA_RENDERER",
        "GOB_BUILD_LIBUIPC",
        "GOB_BUILD_GSPLAT_INFERENCE",
        "GOB_BUILD_OPENUSD",
        "GOB_BUNDLE_OPENUSD_RUNTIME",
    ):
        assert f'{define} = "ON"' in pyproject
    default_requirements = {dep.split(";", 1)[0].strip() for dep in project["dependencies"]}
    for requirement in (
        "mujoco==3.17.0", "mujoco-warp==3.17.0", "newton[onnx]==1.7.0",
        "nvidia-cublas-cu12>=12.8,<13", "nvidia-cuda-runtime-cu12>=12.8,<13",
        "nvidia-cusolver-cu12>=11.7,<12", "nvidia-cusparse-cu12>=12.5,<13",
        "nvidia-nvjitlink-cu12>=12.8,<13", "torch>=2.9", "warp-lang==1.17.0",
    ):
        assert requirement in default_requirements
    assert project["optional-dependencies"] == {"planning-sqp": ["osqp>=1,<2"]}


def test_superdex_build_defaults_include_cpu_sdk_sources() -> None:
    cmake = (backend.ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    assert re.search(r'option\(GOB_BUILD_SUPERDEX\s+"[^"]*"\s+ON\)', cmake)
    assert re.search(r'option\(GOB_SUPERDEX_ENABLE_CUDA\s+"[^"]*"\s+OFF\)', cmake)
    assert backend._SUBMODULE_MARKERS["3rdparty/project_superdex"] == "CMakeLists.txt"


def test_release_wheel_provisions_libuipc_sources_and_native_dependencies() -> None:
    workflow = (
        backend.ROOT / ".github" / "workflows" / "python-publish.yml"
    ).read_text(encoding="utf-8")
    cuda_job = re.search(
        r"^  prepare-cuda-sdk:\n(?P<body>.*?)(?=^  build-luisa:)",
        workflow,
        re.MULTILINE | re.DOTALL,
    )
    luisa_job = re.search(
        r"^  build-luisa:\n(?P<body>.*?)(?=^  build-openusd:)",
        workflow,
        re.MULTILINE | re.DOTALL,
    )
    libuipc_job = re.search(
        r"^  build-libuipc-runtime:\n(?P<body>.*?)(?=^  build-wheels:)",
        workflow,
        re.MULTILINE | re.DOTALL,
    )
    wheel_job = re.search(
        r"^  build-wheels:\n(?P<body>.*?)(?=^  check:)",
        workflow,
        re.MULTILINE | re.DOTALL,
    )
    assert cuda_job is not None
    assert luisa_job is not None
    assert libuipc_job is not None
    assert wheel_job is not None
    cuda = cuda_job.group("body")
    luisa = luisa_job.group("body")
    libuipc = libuipc_job.group("body")
    wheels = wheel_job.group("body")

    assert "needs: prepare-cuda-sdk" in luisa
    assert "needs: prepare-cuda-sdk" in libuipc
    assert "needs: build-luisa" not in libuipc
    assert 'name: cuda-build-sdk' in cuda
    assert 'name: cuda-build-sdk' in luisa
    assert 'name: cuda-build-sdk' in libuipc
    assert "gobot-cuda-build-sdk-v1-${{ runner.os }}-cuda12.8.1" in cuda
    assert "steps.cuda-sdk-cache.outputs.cache-hit != 'true'" in cuda
    assert 'name: luisa-build-inputs' in luisa
    assert 'name: luisa-cuda-build-inputs' not in workflow
    luisa_pack_step = re.search(
        r"      - name: Pack LuisaCompute build inputs\n(?P<body>.*?)"
        r"(?=      - name: Upload LuisaCompute build inputs)",
        luisa,
        re.DOTALL,
    )
    assert luisa_pack_step is not None
    assert "gobot-cuda-toolkit" not in luisa_pack_step.group("body")
    assert "3rdparty/libuipc" in libuipc
    assert "git -C 3rdparty/libuipc submodule sync --recursive" in libuipc
    assert "git -C 3rdparty/libuipc -c protocol.version=2 submodule update" in libuipc
    assert "libtbb-dev" in libuipc
    assert "liburdfdom-dev" in libuipc
    assert "--component libuipc_runtime" in libuipc
    assert "--target gobot_libuipc_solver" in libuipc
    assert "steps.libuipc-cache.outputs.cache-hit != 'true'" in libuipc
    assert "git rev-parse HEAD:3rdparty/libuipc" in libuipc
    assert "git -C 3rdparty/libuipc submodule status --recursive" in libuipc
    assert "include/gobot/physics/ipc_solver_module_api.hpp" in libuipc
    assert "include/gobot/physics/ipc_batch_solver_module_api.hpp" in libuipc
    assert "modules/libuipc_solver" in libuipc
    assert 'name: libuipc-runtime' in libuipc
    assert "-DGOB_LIBUIPC_CUDA_ARCHITECTURES=75" in libuipc
    assert "-DGOB_LIBUIPC_CUDA_DIAGNOSTIC_SUPPRESSIONS=68,20054,20208" in libuipc

    assert "needs: [build-luisa, build-openusd, build-libuipc-runtime]" in wheels
    assert 'name: libuipc-runtime' in wheels
    assert "-DGOB_LIBUIPC_PREBUILT_ROOT=$GOBOT_LIBUIPC_PREBUILT_ROOT" in wheels
    assert "3rdparty/libuipc" not in wheels
    assert "libtbb-dev" not in wheels
    assert "liburdfdom-dev" not in wheels
    assert "libtbb12" in wheels
    assert "liburdfdom-world3.0" in wheels
    assert "-DCMAKE_CUDA_COMPILER_LAUNCHER=ccache" not in wheels
    assert "-DGOB_LIBUIPC_CUDA_ARCHITECTURES" not in wheels
    assert "-DGOB_LIBUIPC_CUDA_DIAGNOSTIC_SUPPRESSIONS" not in wheels
    assert 'CMAKE_BUILD_PARALLEL_LEVEL: "3"' in wheels
    assert "ccache" in wheels
    assert "actions/cache/restore@v4" in wheels
    assert "actions/cache/save@v4" in wheels
    assert "git ls-files -s" in wheels
    assert "CCACHE_MAXSIZE: 1G" in wheels
    assert "py${{ matrix.python-version }}" in wheels
    assert "-DCMAKE_C_COMPILER_LAUNCHER=ccache" in wheels
    assert "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache" in wheels
    assert "3rdparty/project_superdex" in wheels
    assert "gcc-12" in wheels
    assert "g++-12" in wheels
    assert "CC: gcc-12" in wheels
    assert "CXX: g++-12" in wheels
    assert "-DGOB_BUILD_SUPERDEX=OFF" in libuipc
    assert wheels.count('          - "3.1') == 5

    assert "cuda-profiler-api-12-8=12.8.90-1" in workflow
    assert "libcublas-dev-12-8=12.8.4.1-1" in workflow
    assert "libcusolver-dev-12-8=11.7.3.90-1" in workflow
    assert "libcusparse-dev-12-8=12.5.8.93-1" in workflow
    assert "libnvjitlink-dev-12-8=12.8.93-1" in workflow
    assert 'CUDA_PACKAGE_ROOT="$RUNNER_TEMP/gobot-cuda-toolkit"' in cuda
    assert '"${CUDA_PACKAGE_ROOT}/bin/nvcc"' in cuda
    assert '"${CUDA_PACKAGE_ROOT}/nvvm/bin/cicc"' in cuda
    assert '"${CUDA_PACKAGE_ROOT}/include/cuda_profiler_api.h"' in cuda
    assert '"${CUDA_PACKAGE_ROOT}/lib64/libcudadevrt.a"' in cuda
    assert '"${CUDA_PACKAGE_ROOT}/lib64/libnvptxcompiler_static.a"' in cuda
    assert '"${CUDA_PACKAGE_ROOT}/lib64/libnvrtc-builtins_static.a"' in cuda
    assert '"${CUDA_PACKAGE_ROOT}/lib64/libnvrtc_static.a"' in cuda
    assert 'CUDA_PACKAGE_TARGET_ROOT="${CUDA_PACKAGE_ROOT}/targets/x86_64-linux"' in cuda
    assert "ln -s targets/x86_64-linux/include" in workflow
    assert 'GOBOT_CUDA_BUILD_SDK_ROOT="$RUNNER_TEMP/gobot-cuda-toolkit"' in workflow
    assert "-DCUDAToolkit_ROOT=$GOBOT_CUDA_BUILD_SDK_ROOT" in workflow
    assert "--exclude libcublas.so.12" in workflow
    assert "--exclude libcusolver.so.11" in workflow
    assert "--exclude libcusparse.so.12" in workflow
    assert "--exclude libnvJitLink.so.12" in workflow
    cmake = (backend.ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    assert 'set(GOB_LIBUIPC_CUDA_DIAGNOSTIC_SUPPRESSIONS "" CACHE STRING' in cmake
    assert "--diag-suppress=${GOB_LIBUIPC_CUDA_DIAGNOSTIC_SUPPRESSIONS}" in cmake


def test_libuipc_runtime_bundle_has_a_strict_cmake_contract() -> None:
    cmake = (backend.ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    runtime = (
        backend.ROOT / "cmake" / "GobotLibuipcRuntime.cmake"
    ).read_text(encoding="utf-8")
    solver = (
        backend.ROOT / "modules" / "libuipc_solver" / "CMakeLists.txt"
    ).read_text(encoding="utf-8")

    assert 'set(GOB_LIBUIPC_PREBUILT_ROOT "" CACHE PATH' in cmake
    assert "GOB_LIBUIPC_PREBUILT_ROOT requires GOB_BUILD_LIBUIPC=ON" in cmake
    assert "GOB_LIBUIPC_PREBUILT_ROOT requires CMAKE_BUILD_TYPE=Release" in cmake
    assert "gobot_use_libuipc_prebuilt_bundle" in cmake
    for library in (
        "libgobot_libuipc_solver.so",
        "libuipc_backend_cuda.so",
        "libuipc_backend_none.so",
        "libuipc_constitution.so",
        "libuipc_core.so",
        "libuipc_geometry.so",
        "libuipc_io.so",
        "libuipc_sanity_check.so",
    ):
        assert library in runtime
    assert '"\\$ORIGIN:\\$ORIGIN/libuipc/Release/bin"' in runtime
    assert '"\\$ORIGIN"' in runtime
    assert "file(COPY" in runtime
    assert "file(SHA256" in runtime
    assert "string(SHA256 GOBOT_LIBUIPC_BUNDLE_HASH" in runtime
    assert "GOBOT_LIBUIPC_STAGED_BUNDLE_ROOT" in runtime
    assert "GOBOT_LIBUIPC_CACHED_BUNDLE_ROOT" in runtime
    assert (
        'install(DIRECTORY "${GOBOT_LIBUIPC_STAGED_BUNDLE_ROOT}/gobot/"'
        in runtime
    )
    assert 'install(DIRECTORY "${BUNDLE_ROOT}/gobot/"' not in runtime
    assert 'COMPONENT "${GOBOT_LIBUIPC_INSTALL_COMPONENT}"' in runtime
    assert "libuipc_runtime" in solver


def test_libuipc_runtime_bundle_survives_removing_its_input() -> None:
    cmake = shutil.which("cmake")
    compiler = shutil.which("cc")
    if cmake is None or compiler is None:
        raise AssertionError("the libuipc bundle test requires cmake and a C compiler")

    libraries = (
        "libuipc_backend_cuda.so",
        "libuipc_backend_none.so",
        "libuipc_constitution.so",
        "libuipc_core.so",
        "libuipc_geometry.so",
        "libuipc_io.so",
        "libuipc_sanity_check.so",
    )
    licenses = (
        "Octree/LICENSE",
        "GKlib/LICENSE.txt",
        "METIS/LICENSE",
        "cppitertools/LICENSE.md",
        "cpptrace/LICENSE",
        "dylib/LICENSE",
        "fmt/LICENSE.rst",
        "libigl/LICENSE.GPL",
        "libigl/LICENSE.MPL2",
        "libuipc/LICENSE",
        "libuipc/NOTICE",
        "magic_enum/LICENSE",
        "muda/LICENSE",
        "nlohmann_json/LICENSE.MIT",
        "spdlog/LICENSE",
        "tinygltf/LICENSE",
    )

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source_bundle = root / "source-bundle"
        package = source_bundle / "gobot"
        runtime = package / "libuipc" / "Release" / "bin"
        runtime.mkdir(parents=True)
        fixture_source = root / "fixture.c"
        fixture_source.write_text("int gobot_libuipc_fixture(void) { return 0; }\n")

        subprocess.run(
            [
                compiler,
                "-shared",
                "-fPIC",
                os.fspath(fixture_source),
                "-Wl,-rpath,$ORIGIN:$ORIGIN/libuipc/Release/bin",
                "-o",
                os.fspath(package / "libgobot_libuipc_solver.so"),
            ],
            check=True,
        )
        runtime_fixture = root / "libuipc_fixture.so"
        subprocess.run(
            [
                compiler,
                "-shared",
                "-fPIC",
                os.fspath(fixture_source),
                "-Wl,-rpath,$ORIGIN",
                "-o",
                os.fspath(runtime_fixture),
            ],
            check=True,
        )
        for library in libraries:
            shutil.copy2(runtime_fixture, runtime / library)
        for license_path in licenses:
            destination = package / "licenses" / license_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(f"fixture license: {license_path}\n")

        source_dir = root / "project"
        build_dir = root / "build"
        install_dir = root / "install"
        source_dir.mkdir()
        runtime_module = backend.ROOT / "cmake" / "GobotLibuipcRuntime.cmake"
        (source_dir / "CMakeLists.txt").write_text(
            "\n".join(
                (
                    "cmake_minimum_required(VERSION 3.16)",
                    "project(gobot_libuipc_staging_test NONE)",
                    'set(GOB_LIBUIPC_PREBUILT_ROOT "${GOB_LIBUIPC_PREBUILT_ROOT}" CACHE PATH "")',
                    f'include("{runtime_module.as_posix()}")',
                    'gobot_use_libuipc_prebuilt_bundle("${GOB_LIBUIPC_PREBUILT_ROOT}")',
                    "",
                )
            )
        )
        subprocess.run(
            [
                cmake,
                "-S",
                os.fspath(source_dir),
                "-B",
                os.fspath(build_dir),
                f"-DGOB_LIBUIPC_PREBUILT_ROOT={source_bundle}",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )

        cache = (build_dir / "CMakeCache.txt").read_text(encoding="utf-8")
        configured_root = re.search(
            r"^GOB_LIBUIPC_PREBUILT_ROOT:PATH=(?P<root>.+)$",
            cache,
            re.MULTILINE,
        )
        cached_root = re.search(
            r"^GOBOT_LIBUIPC_CACHED_BUNDLE_ROOT:INTERNAL=(?P<root>.+)$",
            cache,
            re.MULTILINE,
        )
        assert configured_root is not None
        assert Path(configured_root.group("root")) == source_bundle
        assert cached_root is not None
        cached_bundle = Path(cached_root.group("root"))
        assert cached_bundle.is_relative_to(build_dir)
        install_script = (build_dir / "cmake_install.cmake").read_text(
            encoding="utf-8"
        )
        assert os.fspath(source_bundle) not in install_script
        assert os.fspath(cached_bundle) in install_script

        removed_bundle = root / "removed-source-bundle"
        source_bundle.rename(removed_bundle)
        subprocess.run(
            [cmake, "-S", os.fspath(source_dir), "-B", os.fspath(build_dir)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                cmake,
                "--install",
                os.fspath(build_dir),
                "--component",
                "libuipc_runtime",
                "--prefix",
                os.fspath(install_dir),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )

        expected_files = sorted(
            path.relative_to(removed_bundle) for path in removed_bundle.rglob("*")
            if path.is_file()
        )
        installed_files = sorted(
            path.relative_to(install_dir) for path in install_dir.rglob("*")
            if path.is_file()
        )
        assert installed_files == expected_files
        for relative_path in expected_files:
            assert (install_dir / relative_path).read_bytes() == (
                removed_bundle / relative_path
            ).read_bytes()

        invalid_bundle = root / "different-missing-bundle"
        invalid_result = subprocess.run(
            [
                cmake,
                "-S",
                os.fspath(source_dir),
                "-B",
                os.fspath(build_dir),
                f"-DGOB_LIBUIPC_PREBUILT_ROOT={invalid_bundle}",
            ],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert invalid_result.returncode != 0
        assert "GOB_LIBUIPC_PREBUILT_ROOT is not a directory" in invalid_result.stdout


def test_publish_workflow_sets_runner_paths_at_step_runtime() -> None:
    workflow = (
        backend.ROOT / ".github" / "workflows" / "python-publish.yml"
    ).read_text(encoding="utf-8")
    job_env_blocks = re.findall(r"^    env:\n(?:^      [^\n]*\n)+", workflow, re.MULTILINE)

    assert all("${{ runner." not in block for block in job_env_blocks)
    assert (
        'echo "CCACHE_DIR=$RUNNER_TEMP/gobot-wheel-ccache" >> "$GITHUB_ENV"'
        in workflow
    )


def test_publish_workflow_does_not_run_on_master_push() -> None:
    workflow = (
        backend.ROOT / ".github" / "workflows" / "python-publish.yml"
    ).read_text(encoding="utf-8")
    trigger_block = re.search(
        r"^on:\n(?P<body>.*?)(?=^permissions:)",
        workflow,
        re.MULTILINE | re.DOTALL,
    )
    assert trigger_block is not None
    triggers = trigger_block.group("body")
    assert "push:" not in triggers
    assert "release:" in triggers
    assert "workflow_dispatch:" in triggers
    assert "default: false" in triggers


def test_cmake_shares_python_bindings_checks_xxd_and_has_no_invalid_output_dir_props() -> None:
    cmake = (backend.ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    ci = (backend.ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    assert "add_library(gobot_python_bindings OBJECT ${GOBOT_PYTHON_BINDING_SOURCES})" in cmake
    assert cmake.count("$<TARGET_OBJECTS:gobot_python_bindings>") == 2
    assert "CMAKE_ARCHIVE_OUTPUT_DIRECTORY" not in cmake
    assert "CMAKE_LIBRARY_OUTPUT_DIRECTORY" not in cmake
    assert "CMAKE_RUNTIME_OUTPUT_DIRECTORY" not in cmake
    assert "find_program(GOBOT_XXD_EXECUTABLE NAMES xxd)" in cmake
    assert "xxd" in ci


def test_removed_warp_ipc_demo_is_not_packaged() -> None:
    cmake = (backend.ROOT / "CMakeLists.txt").read_text(encoding="utf-8")

    assert 'DESTINATION "gobot/examples" COMPONENT python' in cmake
    assert 'PATTERN "warp_ipc/assets" EXCLUDE' not in cmake
    assert 'PATTERN "*.ptx" EXCLUDE' in cmake
    assert not (backend.ROOT / "examples" / "warp_ipc").exists()


def test_wheel_and_editable_hooks_prepare_dependencies() -> None:
    with (
        patch.object(backend, "_ensure_native_sdks") as ensure,
        patch.object(backend._backend, "build_wheel", return_value="gobot.whl") as wheel,
        patch.object(
            backend._backend, "build_editable", return_value="gobot-editable.whl"
        ) as editable,
    ):
        assert backend.build_wheel("dist") == "gobot.whl"
        assert backend.build_editable("dist") == "gobot-editable.whl"

    assert ensure.call_count == 2
    wheel.assert_called_once_with("dist", None, None)
    editable.assert_called_once_with("dist", None, None)


def test_metadata_and_sdist_do_not_prepare_dependencies() -> None:
    with (
        patch.object(backend, "_ensure_native_sdks") as ensure,
        patch.object(
            backend._backend,
            "prepare_metadata_for_build_wheel",
            return_value="gobot.dist-info",
        ),
        patch.object(backend._backend, "build_sdist", return_value="gobot.tar.gz"),
    ):
        assert (
            backend.prepare_metadata_for_build_wheel("metadata")
            == "gobot.dist-info"
        )
        assert backend.build_sdist("dist") == "gobot.tar.gz"

    ensure.assert_not_called()


def test_skip_environment_avoids_dependency_commands() -> None:
    with (
        patch.dict(os.environ, {backend.SKIP_BOOTSTRAP_ENV: "1"}),
        patch.object(backend, "_run") as run,
    ):
        backend._ensure_native_sdks()
    run.assert_not_called()


def test_build_tool_prefers_current_virtual_environment() -> None:
    with tempfile.TemporaryDirectory() as directory:
        environment = Path(directory)
        tool = environment / "bin/cmake"
        tool.parent.mkdir()
        tool.touch(mode=0o755)
        with (
            patch.object(backend.sys, "prefix", os.fspath(environment)),
            patch.object(backend.sys, "base_prefix", "/usr"),
            patch.object(backend.shutil, "which", return_value="/usr/bin/cmake"),
        ):
            assert backend._find_build_tool("cmake") == os.fspath(tool)


def test_native_sdk_bootstrap_uses_dependency_only_cmake_project() -> None:
    invocations: list[tuple[list[str], Path]] = []

    def run(command: list[str], *, cwd: Path = backend.ROOT) -> None:
        invocations.append((command, cwd))

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        with (
            patch.object(backend, "ROOT", root),
            patch.object(backend, "_SDK_ARTIFACTS", ()),
            patch.object(backend, "_ensure_source_dependencies"),
            patch.object(
                backend,
                "_find_build_tool",
                side_effect=lambda name: f"/tools/{name}",
            ),
            patch.object(backend, "_run", side_effect=run),
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop(backend.SKIP_BOOTSTRAP_ENV, None)
            backend._ensure_native_sdks()

    assert len(invocations) == 2
    configure = invocations[0][0]
    build = invocations[1][0]
    assert configure[:3] == ["/tools/cmake", "-S", os.fspath(root)]
    assert "-DGOB_BUILD_DEPENDENCIES_ONLY=ON" in configure
    assert "-DGOB_DEPENDENCY_BUILD_LUISA=ON" in configure
    assert "-DGOB_DEPENDENCY_BUILD_GSPLAT=ON" in configure
    assert "-DGOB_DEPENDENCY_BUILD_OPENUSD=ON" in configure
    assert build[-2:] == ["--target", "gobot_dependencies"]


def test_checkout_submodules_are_revalidated_at_pinned_gitlinks() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        root.joinpath(".git").mkdir()
        coal_cmake = root / "3rdparty/coal/cmake"
        coal_cmake.mkdir(parents=True)
        (coal_cmake / "base.cmake").touch()
        luisa_root = root / "3rdparty/luisa_compute"
        for marker in backend._LUISA_NESTED_MARKERS:
            path = luisa_root / marker
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        libuipc_root = root / "3rdparty/libuipc"
        for marker in backend._LIBUIPC_NESTED_MARKERS:
            path = libuipc_root / marker
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

        with (
            patch.object(
                backend,
                "_missing_submodule_paths",
                return_value=[],
            ),
            patch.object(
                backend,
                "_submodule_status",
                side_effect=[
                    ("-abc 3rdparty/openusd",),
                    (" abc 3rdparty/openusd",),
                    ("-def scripts/SymEigen",),
                    (" def scripts/SymEigen",),
                    ("-123 src/ext/reproc",),
                    (" 123 src/ext/reproc",),
                    ("-456 cmake",),
                    (" 456 cmake",),
                ],
            ),
            patch.object(backend.shutil, "which", return_value="/usr/bin/git"),
            patch.object(backend, "_run") as run,
        ):
            backend._ensure_source_dependencies(root)

    assert run.call_count == 8
    update = run.call_args_list[1].args[0]
    assert "3rdparty/coal" in update
    assert "3rdparty/assimp" in update
    assert "3rdparty/luisa_compute" in update
    assert "3rdparty/openusd" in update
    assert "3rdparty/project_superdex" in update
    assert "--depth=1" in update
    libuipc_update = run.call_args_list[3].args[0]
    assert "--recursive" in libuipc_update
    assert run.call_args_list[3].kwargs["cwd"] == libuipc_root
    luisa_update = run.call_args_list[5].args[0]
    assert "--recursive" in luisa_update
    assert run.call_args_list[5].kwargs["cwd"] == luisa_root
    assert "--recursive" in run.call_args_list[7].args[0]
    assert run.call_args_list[7].kwargs["cwd"] == coal_cmake.parent


def test_pinned_checkout_does_not_run_submodule_update() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        root.joinpath(".git").mkdir()
        coal_cmake = root / "3rdparty/coal/cmake"
        coal_cmake.mkdir(parents=True)
        (coal_cmake / "base.cmake").touch()
        luisa_root = root / "3rdparty/luisa_compute"
        for marker in backend._LUISA_NESTED_MARKERS:
            path = luisa_root / marker
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        libuipc_root = root / "3rdparty/libuipc"
        for marker in backend._LIBUIPC_NESTED_MARKERS:
            path = libuipc_root / marker
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

        with (
            patch.object(backend, "_missing_submodule_paths", return_value=[]),
            patch.object(
                backend,
                "_submodule_status",
                return_value=(" abc pinned/submodule",),
            ),
            patch.object(backend.shutil, "which", return_value="/usr/bin/git"),
            patch.object(backend, "_run") as run,
        ):
            backend._ensure_source_dependencies(root)

    run.assert_not_called()


def test_mismatched_checkout_is_not_overwritten() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        root.joinpath(".git").mkdir()
        with (
            patch.object(backend, "_missing_submodule_paths", return_value=[]),
            patch.object(
                backend,
                "_submodule_status",
                return_value=("+abc 3rdparty/openusd",),
            ),
            patch.object(backend.shutil, "which", return_value="/usr/bin/git"),
            patch.object(backend, "_run") as run,
        ):
            try:
                backend._ensure_source_dependencies(root)
            except RuntimeError as error:
                message = str(error)
            else:
                raise AssertionError("mismatched submodule was accepted")

    run.assert_not_called()
    assert "different from the superproject gitlink" in message


def test_source_archive_without_submodules_fails_clearly() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        with patch.object(
            backend, "_missing_submodule_paths", return_value=["3rdparty/openusd"]
        ):
            try:
                backend._ensure_source_dependencies(root)
            except RuntimeError as error:
                message = str(error)
            else:
                raise AssertionError("missing source dependencies were accepted")

    assert "published binary wheel" in message
    assert "3rdparty/openusd" in message


def test_luisa_finds_system_compilers_without_gcc11() -> None:
    cmake = backend._find_build_tool("cmake")
    ninja = backend._find_build_tool("ninja")
    cc = shutil.which("cc")
    cxx = shutil.which("c++")
    assert cmake and ninja and cc and cxx, "compiler discovery test requires CMake, Ninja, cc and c++"
    with tempfile.TemporaryDirectory(prefix="gobot-compiler-discovery-") as directory:
        root = Path(directory)
        sources = root / "deps" / "luisa_compute"
        sources.mkdir(parents=True)
        (sources / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(compiler_probe LANGUAGES C CXX)\n"
            "add_library(compiler_probe STATIC probe.cpp)\n"
            "install(TARGETS compiler_probe ARCHIVE DESTINATION lib)\n"
        )
        (sources / "probe.cpp").write_text("int compiler_probe() { return 0; }\n")
        for name in ("reproc", "spdlog"):
            marker = sources / "src" / "ext" / name / "CMakeLists.txt"
            marker.parent.mkdir(parents=True)
            marker.touch()
        tools = root / "sysroot" / "usr" / "bin"
        tools.mkdir(parents=True)
        (tools / "cc").symlink_to(cc)
        (tools / "c++").symlink_to(cxx)
        project = root / "project"
        project.mkdir()
        module = backend.ROOT / "cmake" / "GobotDependencies.cmake"
        (project / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(compiler_discovery NONE)\n"
            f'set(CMAKE_FIND_ROOT_PATH "{root / "sysroot"}")\n'
            "set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM ONLY)\n"
            f'set(GOBOT_DEPENDENCY_SOURCE_ROOT "{root / "deps"}" CACHE PATH "")\n'
            f'set(GOBOT_DEPENDENCY_BUILD_ROOT "{root / "sdks"}" CACHE PATH "")\n'
            'set(GOB_DEPENDENCY_BUILD_GSPLAT OFF CACHE BOOL "")\n'
            'set(GOB_DEPENDENCY_BUILD_OPENUSD OFF CACHE BOOL "")\n'
            f'include("{module}")\n'
        )
        build = root / "build"
        result = subprocess.run([cmake, "-S", str(project), "-B", str(build), "-G", "Ninja",
                                 f"-DCMAKE_MAKE_PROGRAM:FILEPATH={ninja}"],
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        command = (build / "gobot_luisa_sdk-prefix/tmp/gobot_luisa_sdk-cfgcmd.txt").read_text()
        assert f"-DCMAKE_C_COMPILER:FILEPATH={tools / 'cc'}" in command, command
        assert f"-DCMAKE_CXX_COMPILER:FILEPATH={tools / 'c++'}" in command, command
        result = subprocess.run([cmake, "--build", str(build), "--target", "gobot_dependencies"],
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        assert (root / "sdks/luisa_compute/install/lib/libcompiler_probe.a").is_file()


def test_gsplat_sdk_preserves_cached_generator_and_repairs_missing_tool() -> None:
    cmake = backend._find_build_tool("cmake")
    ninja = backend._find_build_tool("ninja")
    make = shutil.which("gmake") or shutil.which("make")
    assert cmake and ninja and make, "generator regression requires CMake, Ninja and Make"
    tools = {"Ninja": ninja, "Unix Makefiles": make}

    for sdk_generator, parent_generator, missing_tool in (
        ("Ninja", "Unix Makefiles", False),
        ("Unix Makefiles", "Ninja", False),
        ("Ninja", "Unix Makefiles", True),
        (None, "Ninja", False),
    ):
        with tempfile.TemporaryDirectory(prefix="gobot-gsplat-generator-") as directory:
            root = Path(directory)
            source = root / "deps/gsplat_inference"
            source.mkdir(parents=True)
            (source / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.16)\n"
                "project(gsplat_generator_probe LANGUAGES CXX)\n"
                "add_library(gobot_gsplat_inference STATIC probe.cpp)\n"
                "install(TARGETS gobot_gsplat_inference ARCHIVE DESTINATION lib)\n"
            )
            (source / "probe.cpp").write_text("int generator_probe() { return 1; }\n")
            sdk = root / "sdks/gsplat_inference/sdk-build"

            def run(command: list[str]) -> None:
                result = subprocess.run(command, capture_output=True, text=True)
                assert result.returncode == 0, result.stdout + result.stderr

            if sdk_generator:
                run([cmake, "-S", str(source), "-B", str(sdk), "-G", sdk_generator,
                     f"-DCMAKE_MAKE_PROGRAM:FILEPATH={tools[sdk_generator]}"])
                if missing_tool:
                    cache = sdk / "CMakeCache.txt"
                    cache.write_text(re.sub(
                        r"^CMAKE_MAKE_PROGRAM:FILEPATH=.*$",
                        "CMAKE_MAKE_PROGRAM:FILEPATH=/deleted/build-env/ninja",
                        cache.read_text(), flags=re.MULTILINE,
                    ))

            project = root / "project"
            project.mkdir()
            module = backend.ROOT / "cmake/GobotDependencies.cmake"
            (project / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.16)\n"
                "project(gsplat_wrapper NONE)\n"
                f'set(GOBOT_DEPENDENCY_SOURCE_ROOT "{root / "deps"}" CACHE PATH "")\n'
                f'set(GOBOT_DEPENDENCY_BUILD_ROOT "{root / "sdks"}" CACHE PATH "")\n'
                'set(GOB_DEPENDENCY_BUILD_LUISA OFF CACHE BOOL "")\n'
                'set(GOB_DEPENDENCY_BUILD_OPENUSD OFF CACHE BOOL "")\n'
                f'include("{module}")\n'
            )
            wrapper = root / "wrapper"
            run([cmake, "-S", str(project), "-B", str(wrapper), "-G", parent_generator,
                 f"-DCMAKE_MAKE_PROGRAM:FILEPATH={tools[parent_generator]}"])
            run([cmake, "--build", str(wrapper), "--target", "gobot_gsplat_sdk"])
            assert (root / "sdks/gsplat_inference/install/lib/libgobot_gsplat_inference.a").is_file()
            expected = sdk_generator or parent_generator
            assert f"CMAKE_GENERATOR:INTERNAL={expected}\n" in (sdk / "CMakeCache.txt").read_text()
            assert f"CMAKE_GENERATOR:INTERNAL={parent_generator}\n" in (wrapper / "CMakeCache.txt").read_text()
            assert "/deleted/build-env/ninja" not in (sdk / "CMakeCache.txt").read_text()


def test_gsplat_finds_cuda_toolkit_without_nvcc_on_path() -> None:
    cmake = backend._find_build_tool("cmake")
    ninja = backend._find_build_tool("ninja")
    nvcc = Path("/usr/local/cuda/bin/nvcc")
    if not cmake or not ninja or not nvcc.is_file():
        print("Skipping gsplat compiler discovery: no standard CUDA Toolkit")
        return
    version = subprocess.run(
        [cmake, "--version"], check=True, capture_output=True, text=True
    )
    match = re.search(r"cmake version (\d+)\.(\d+)", version.stdout)
    if not match or tuple(map(int, match.groups())) < (3, 26):
        print("Skipping gsplat compiler discovery: CMake 3.26+ required")
        return

    environment = os.environ.copy()
    for name in ("CUDACXX", "CUDAToolkit_ROOT", "CUDA_PATH"):
        environment.pop(name, None)
    environment["PATH"] = os.pathsep.join(
        directory
        for directory in environment.get("PATH", "").split(os.pathsep)
        if directory and not (Path(directory) / "nvcc").is_file()
    )
    assert shutil.which("nvcc", path=environment["PATH"]) is None

    with tempfile.TemporaryDirectory(prefix="gobot-gsplat-discovery-") as directory:
        build = Path(directory) / "build"
        result = subprocess.run(
            [
                cmake,
                "-S", str(backend.ROOT / "3rdparty/gsplat_inference"),
                "-B", str(build),
                "-G", "Ninja",
                f"-DCMAKE_MAKE_PROGRAM:FILEPATH={ninja}",
                # Reproduce the cache left behind by the failed editable build.
                "-DCMAKE_CUDA_COMPILER:FILEPATH=CMAKE_CUDA_COMPILER-NOTFOUND",
                "-DGOBOT_GSPLAT_CUDA_ARCHITECTURES=75-real",
            ],
            env=environment,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        cache = (build / "CMakeCache.txt").read_text()
        compiler = re.search(r"^CMAKE_CUDA_COMPILER:[^=]+=(.+)$", cache, re.MULTILINE)
        assert compiler and Path(compiler.group(1)) == nvcc, result.stdout + result.stderr


def main() -> None:
    test_python_build_defaults_enable_complete_native_runtime()
    test_superdex_build_defaults_include_cpu_sdk_sources()
    test_release_wheel_provisions_libuipc_sources_and_native_dependencies()
    test_libuipc_runtime_bundle_has_a_strict_cmake_contract()
    test_libuipc_runtime_bundle_survives_removing_its_input()
    test_publish_workflow_sets_runner_paths_at_step_runtime()
    test_removed_warp_ipc_demo_is_not_packaged()
    test_wheel_and_editable_hooks_prepare_dependencies()
    test_metadata_and_sdist_do_not_prepare_dependencies()
    test_skip_environment_avoids_dependency_commands()
    test_build_tool_prefers_current_virtual_environment()
    test_luisa_finds_system_compilers_without_gcc11()
    test_gsplat_sdk_preserves_cached_generator_and_repairs_missing_tool()
    test_gsplat_finds_cuda_toolkit_without_nvcc_on_path()
    test_native_sdk_bootstrap_uses_dependency_only_cmake_project()
    test_checkout_submodules_are_revalidated_at_pinned_gitlinks()
    test_pinned_checkout_does_not_run_submodule_update()
    test_mismatched_checkout_is_not_overwritten()
    test_source_archive_without_submodules_fails_clearly()


if __name__ == "__main__":
    main()
