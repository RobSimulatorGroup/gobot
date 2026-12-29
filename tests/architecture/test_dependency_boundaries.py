from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]')


def source_files(root: Path, suffixes: set[str]) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.suffix in suffixes)


def python_package_parts(path: Path, python_root: Path) -> tuple[str, ...]:
    rel = path.relative_to(python_root).with_suffix("")
    parts = rel.parts
    if parts and parts[-1] == "__init__":
        return parts[:-1]
    return parts[:-1]


def resolve_python_import_targets(
    source_text: str, *, package_parts: tuple[str, ...], filename: str = "<string>"
) -> list[tuple[int, str]]:
    """Resolve all absolute module and imported-member targets from Python source."""
    tree = ast.parse(source_text, filename=filename)
    targets: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                targets.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                base_parts = tuple(node.module.split(".")) if node.module else ()
            else:
                ascend = node.level - 1
                if ascend > len(package_parts):
                    base_parts = ()
                elif ascend == 0:
                    base_parts = package_parts
                else:
                    base_parts = package_parts[:-ascend]
                if node.module:
                    base_parts = base_parts + tuple(node.module.split("."))
            base = ".".join(base_parts)
            if base:
                targets.append((node.lineno, base))
            for alias in node.names:
                if alias.name == "*":
                    continue
                member = f"{base}.{alias.name}" if base else alias.name
                targets.append((node.lineno, member))
    return targets


def check_python_import_boundaries(
    source_text: str,
    *,
    package_parts: tuple[str, ...],
    forbidden_prefixes: tuple[str, ...],
    filename: str = "<string>",
) -> list[tuple[int, str]]:
    """Return ``(lineno, target)`` pairs matching any forbidden module prefix."""
    hits: list[tuple[int, str]] = []
    seen: set[tuple[int, str]] = set()
    for lineno, target in resolve_python_import_targets(
        source_text, package_parts=package_parts, filename=filename
    ):
        if any(
            target == prefix or target.startswith(f"{prefix}.")
            for prefix in forbidden_prefixes
        ):
            entry = (lineno, target)
            if entry not in seen:
                seen.add(entry)
                hits.append(entry)
    return hits


RL_TASK_PACKAGES = (
    "gobot.rl.locomotion",
    "gobot.rl.tracking",
    "gobot.rl.supermimic",
    "gobot.rl.motion_amp",
)

RL_TRAINING_TASK_ADAPTERS = {
    "locomotion.py": "gobot.rl.locomotion",
}

RL_TRAINING_TASK_ADAPTER_MODULES = {
    rel_name: "gobot.rl.training." + Path(rel_name).with_suffix("").as_posix().replace("/", ".")
    for rel_name in RL_TRAINING_TASK_ADAPTERS
}

RL_TRAINING_RSL_RL_ALLOWED = frozenset({"rsl_rl_loop.py", *RL_TRAINING_TASK_ADAPTERS})


def rl_training_forbidden_prefixes(rel_name: str) -> tuple[str, ...]:
    """Return forbidden import prefixes for a module inside ``gobot.rl.training``."""
    allowed_task = RL_TRAINING_TASK_ADAPTERS.get(rel_name)
    forbidden = [pkg for pkg in RL_TASK_PACKAGES if pkg != allowed_task]
    for adapter_rel, adapter_mod in RL_TRAINING_TASK_ADAPTER_MODULES.items():
        if adapter_rel != rel_name:
            forbidden.append(adapter_mod)
    if rel_name not in RL_TRAINING_RSL_RL_ALLOWED:
        forbidden.append("rsl_rl")
    return tuple(forbidden)


def rl_task_forbidden_prefixes(short_name: str, rel_name: str = "") -> tuple[str, ...]:
    """Return forbidden import prefixes for a module inside an RL task package."""
    del rel_name
    task_pkg = f"gobot.rl.{short_name}"
    forbidden = [pkg for pkg in RL_TASK_PACKAGES if pkg != task_pkg]
    for adapter_rel, adapter_mod in RL_TRAINING_TASK_ADAPTER_MODULES.items():
        adapter_task = RL_TRAINING_TASK_ADAPTERS[adapter_rel]
        if adapter_task != task_pkg:
            forbidden.append(adapter_mod)
    return tuple(forbidden)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--config", default="Release")
    args = parser.parse_args()
    violations: list[str] = []
    if args.build_dir is not None:
        manifest = args.build_dir / f"physics_dependencies_{args.config}.txt"
        if not manifest.is_file():
            violations.append(f"missing evaluated physics target manifest: {manifest}")
        else:
            expected_sources = {
                "physics_world.cpp": "gobot_physics_core",
                "physics_world_terrain_sensors.cpp": "gobot_physics_core",
                "physics_scene_compiler.cpp": "gobot_physics_scene_compile",
                "ipc_scene_compiler.cpp": "gobot_physics_ipc_compile",
                "mujoco_scene_compiler.cpp": "gobot_physics_mujoco_compile",
                "mujoco_physics_world.cpp": "gobot_physics_mujoco_cpu",
                "mujoco_physics_world_state.cpp": "gobot_physics_mujoco_cpu",
                "mujoco_physics_world_robot_batch.cpp": "gobot_physics_mujoco_cpu",
            }
            seen = set()
            for line in manifest.read_text().splitlines():
                target, sources, includes, links = line.split("|")
                for source in sources.split(";"):
                    name = Path(source).name
                    if name in expected_sources:
                        seen.add(name)
                        if target != expected_sources[name]:
                            violations.append(f"{name} compiled by wrong target {target}")
                    if target == "gobot_physics_core" and (
                        name.startswith("mujoco_physics_world")
                        or name.startswith("superdex_physics_world")
                    ):
                        violations.append(f"gobot_physics_core unexpectedly compiles backend source {name}")
                for token in ("glad", "/stb", "/gli", "/superdex/", "SuperDex::"):
                    if token in includes or token in links:
                        violations.append(f"{target} inherits unrelated SDK dependency {token}")
                if target in {"gobot_physics_core", "gobot_physics_scene_compile", "gobot_physics_ipc_compile"}:
                    if any(part.startswith(("mujoco", "mjbatch"))
                           for include in includes.split(";") for part in Path(include.lower()).parts):
                        violations.append(f"{target} inherits MuJoCo implementation headers")
            for name in expected_sources.keys() - seen:
                violations.append(f"compiler target missing source {name}")

    physics_headers = source_files(ROOT / "include/gobot/physics", {".hpp", ".h"})
    physics_sources = source_files(ROOT / "src/gobot/physics", {".cpp", ".cc", ".hpp", ".h"})

    scene_compiler_sources = {
        "physics_scene_compiler.cpp",
    }
    for path in [*physics_headers, *physics_sources]:
        # Compiler implementations are the explicit Scene -> runtime artifact
        # boundary. Physics runtime headers and all other sources stay Scene-free.
        if path.name in scene_compiler_sources:
            continue
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            match = INCLUDE_RE.match(line)
            if match and match.group(1).startswith("gobot/scene/"):
                violations.append(
                    f"{path.relative_to(ROOT)}:{line_number}: physics runtime depends on Scene header "
                    f"{match.group(1)!r}"
                )

    backend_root = ROOT / "src/gobot/physics/backends"
    for path in source_files(backend_root, {".cpp", ".cc", ".hpp", ".h"}):
        text = path.read_text(encoding="utf-8")
        if "source_path" in text:
            violations.append(
                f"{path.relative_to(ROOT)}: physics backend references authoring import provenance 'source_path'"
            )

    for root in (ROOT / "include/gobot/physics", ROOT / "src/gobot/physics"):
        for path in source_files(root, {".cpp", ".cc", ".hpp", ".h"}):
            if "BuildFromScene" in path.read_text(encoding="utf-8"):
                violations.append(
                    f"{path.relative_to(ROOT)}: physics API reintroduces direct Scene traversal through BuildFromScene"
                )

    for relative in (
        "src/gobot/physics/ipc_scene_compiler.cpp",
        "src/gobot/physics/backends/mujoco_scene_compiler.cpp",
        "include/gobot/physics/ipc_solver.hpp",
    ):
        text = (ROOT / relative).read_text()
        for token in ("mujoco_physics_world.hpp", "physics_scene_compiler.hpp", "CompileArtifactOnly", "GetChild("):
            if token in text:
                violations.append(f"{relative}: artifact compiler/runtime boundary contains {token}")
    if "ipc_scene_compiler.hpp" in (ROOT / "include/gobot/physics/ipc_solver.hpp").read_text():
        violations.append("IPC solver depends on compiler instead of artifact contract")

    python_binding_root = ROOT / "src/gobot/python"
    forbidden_binding_tokens = {
        "mjModel": "MuJoCo model pointer",
        "mjData": "MuJoCo data pointer",
        "mj_loadXML": "direct MuJoCo XML runtime path",
        "ModelForEnvironment": "backend runtime pointer accessor",
        "joint_bindings_": "MuJoCo joint binding storage",
        "link_bindings_": "MuJoCo link binding storage",
        "sensor_bindings_": "MuJoCo sensor binding storage",
        "command_rng_": "locomotion command RNG ownership",
        "ResampleCommand(": "locomotion command sampling implementation",
        "LocomotionCommandRuntime command_runtime_": "standalone locomotion command storage",
        "foot_contact_time_": "locomotion contact-history storage",
        "foot_air_time_": "locomotion contact-history storage",
        "foot_peak_height_": "locomotion contact-history storage",
        "void CopyPhysicsState(": "locomotion robot-state extraction",
        "std::vector<float> base_position_;": "locomotion base-state storage",
        "std::vector<float> base_quaternion_;": "locomotion base-state storage",
        "std::vector<float> base_linear_velocity_body_;": "locomotion base-state storage",
        "std::vector<float> joint_position_;": "locomotion joint-state storage",
        "std::vector<float> link_position_;": "locomotion link-state storage",
        "std::vector<float> foot_position_;": "locomotion foot-state storage",
        "std::vector<float> height_scan_;": "locomotion sensor-state storage",
        "reward_terms_": "task reward scratch storage",
        "actor_obs_": "task observation scratch storage",
        "critic_obs_": "task observation scratch storage",
    }
    for path in source_files(python_binding_root, {".cpp", ".cc", ".hpp", ".h"}):
        text = path.read_text(encoding="utf-8")
        for line_number, line in enumerate(text.splitlines(), 1):
            match = INCLUDE_RE.match(line)
            if match and (
                match.group(1).startswith("mujoco/")
                or match.group(1).startswith("gobot/physics/backends/")
            ):
                violations.append(
                    f"{path.relative_to(ROOT)}:{line_number}: Python binding includes backend header "
                    f"{match.group(1)!r}"
                )
        for token, description in forbidden_binding_tokens.items():
            if token in text:
                violations.append(
                    f"{path.relative_to(ROOT)}: Python binding references {description} ({token})"
                )
        if "GOBOT_HAS_MUJOCO" in text:
            violations.append(
                f"{path.relative_to(ROOT)}: Python binding branches on backend compile definition 'GOBOT_HAS_MUJOCO'"
            )

    locomotion_runtime_files = (
        ROOT / "include/gobot/simulation/locomotion_command_runtime.hpp",
        ROOT / "src/gobot/simulation/locomotion_command_runtime.cpp",
        ROOT / "include/gobot/simulation/locomotion_batch_runtime.hpp",
        ROOT / "src/gobot/simulation/locomotion_batch_runtime.cpp",
    )
    for path in locomotion_runtime_files:
        text = path.read_text(encoding="utf-8")
        for token in ("pybind11", "py::", "numpy"):
            if token in text:
                violations.append(
                    f"{path.relative_to(ROOT)}: simulation locomotion runtime depends on Python token {token!r}"
                )

    physics_server_source = ROOT / "src/gobot/physics/physics_server.cpp"
    physics_server_text = physics_server_source.read_text(encoding="utf-8")
    if "gobot/physics/backends/" in physics_server_text:
        violations.append(
            "src/gobot/physics/physics_server.cpp: physics service directly includes a backend implementation"
        )

    renderer_scene_interface = ROOT / "include/gobot/rendering/renderer_scene_render.hpp"
    renderer_scene_text = renderer_scene_interface.read_text(encoding="utf-8")
    for token, description in {
        "const Node*": "authored Scene node pointer",
        "const Camera3D*": "authored camera node pointer",
    }.items():
        if token in renderer_scene_text:
            violations.append(
                f"{renderer_scene_interface.relative_to(ROOT)}: render backend interface exposes "
                f"{description} ({token})"
            )

    opengl_scene_source = ROOT / "src/gobot/drivers/opengl/rasterizer_scene_gl.cpp"
    opengl_scene_text = opengl_scene_source.read_text(encoding="utf-8")
    if "CollectSceneRenderItems" in opengl_scene_text:
        violations.append(
            f"{opengl_scene_source.relative_to(ROOT)}: OpenGL backend traverses the authored Scene tree"
        )
    for line_number, line in enumerate(opengl_scene_text.splitlines(), 1):
        match = INCLUDE_RE.match(line)
        if match and match.group(1).startswith("gobot/scene/"):
            violations.append(
                f"{opengl_scene_source.relative_to(ROOT)}:{line_number}: OpenGL scene backend "
                f"includes Scene header {match.group(1)!r}"
            )

    separated_services = {
        "include/gobot/scene/scene_query_types.hpp": (
            "gobot/scene/window.hpp", "gobot/core/os/window.hpp", "gobot/core/events/",
            "gobot/simulation/", "gobot/drivers/", "gobot/editor/",
        ),
        "include/gobot/scene/scene_tree.hpp": (
            "gobot/scene/window.hpp", "gobot/core/os/window.hpp", "gobot/core/events/",
            "gobot/simulation/", "gobot/drivers/", "gobot/editor/",
        ),
        "src/gobot/scene/scene_tree.cpp": (
            "gobot/scene/window.hpp", "gobot/core/os/window.hpp", "gobot/core/events/",
            "gobot/simulation/", "gobot/drivers/", "gobot/editor/",
        ),
        "include/gobot/rendering/render_server.hpp": (
            "gobot/scene/scene_tree.hpp", "gobot/scene/window.hpp", "gobot/core/os/window.hpp",
        ),
        "src/gobot/rendering/render_server.cpp": (
            "gobot/scene/scene_tree.hpp", "gobot/scene/window.hpp", "gobot/core/os/window.hpp",
        ),
        "src/gobot/editor/imgui/imgui_manager.cpp": (
            "gobot/scene/scene_tree.hpp", "gobot/scene/window.hpp",
        ),
        "src/gobot/main/engine_context.cpp": ("gobot/python/",),
        "src/gobot/drivers/opengl/debug_draw_gl.cpp": (
            "gobot/scene/", "gobot/simulation/", "gobot/physics/backends/",
            "gobot/physics/physics_scene_compiler.hpp", "gobot/physics/physics_world.hpp",
            "gobot/physics/physics_server.hpp",
        ),
        "src/gobot/simulation/simulation_worker.cpp": ("gobot/scene/", "gobot/editor/", "gobot/python/"),
        "include/gobot/simulation/scene_bundle_runtime.hpp": (
            "gobot/scene/node.hpp", "gobot/scene/scene_tree.hpp", "gobot/scene/window.hpp",
            "gobot/core/os/window.hpp", "gobot/rendering/", "gobot/drivers/",
            "gobot/editor/", "gobot/python/", "mujoco/", "gobot/physics/backends/",
        ),
        "src/gobot/simulation/scene_bundle_runtime.cpp": (
            "gobot/scene/node.hpp", "gobot/scene/scene_tree.hpp", "gobot/scene/window.hpp",
            "gobot/core/os/window.hpp", "gobot/rendering/", "gobot/drivers/",
            "gobot/editor/", "gobot/python/", "mujoco/", "gobot/physics/backends/",
        ),
        "src/gobot/tools/gobot_bundle_run_main.cpp": (
            "gobot/scene/node.hpp", "gobot/scene/scene_tree.hpp", "gobot/scene/window.hpp",
            "gobot/core/os/window.hpp", "gobot/rendering/", "gobot/drivers/",
            "gobot/editor/", "gobot/python/", "mujoco/", "gobot/physics/backends/",
        ),
    }
    for relative, forbidden in separated_services.items():
        for line_number, line in enumerate((ROOT / relative).read_text().splitlines(), 1):
            match = INCLUDE_RE.match(line)
            if match and match.group(1).startswith(forbidden):
                violations.append(f"{relative}:{line_number}: service boundary includes {match.group(1)!r}")

    for relative in (
        "include/gobot/scene/scene_tree.hpp",
        "src/gobot/scene/scene_tree.cpp",
    ):
        text = (ROOT / relative).read_text(encoding="utf-8")
        for token in ("s_singleton", "GetInstance"):
            if token in text:
                violations.append(
                    f"{relative}: SceneTree must remain singleton-free (found {token!r})"
                )

    # P3-2a architecture guard: group and type query indices must be owned per SceneTree,
    # never stored in global/static/thread_local registries.
    for relative in (
        "include/gobot/scene/scene_query_types.hpp",
        "include/gobot/scene/scene_tree.hpp",
        "src/gobot/scene/scene_tree.cpp",
        "include/gobot/scene/node.hpp",
        "src/gobot/scene/node.cpp",
    ):
        text = (ROOT / relative).read_text(encoding="utf-8")
        if "thread_local" in text:
            violations.append(
                f"{relative}: SceneTree/Node query indices must not use thread_local registries"
            )
        if re.search(
            r"\bstatic\s+[^;\n]*(unordered_map|map|unordered_set|set|vector)[^;\n]*(group|type|node)",
            text,
            re.IGNORECASE,
        ):
            violations.append(
                f"{relative}: SceneTree/Node must not use static global group/type registries"
            )

    for relative in (
        "include/gobot/rendering/render_server.hpp",
        "src/gobot/rendering/render_server.cpp",
        "src/gobot/editor/editor.cpp",
        "src/gobot/editor/imgui/imgui_manager.cpp",
    ):
        text = (ROOT / relative).read_text(encoding="utf-8")
        if "SceneTree::GetInstance" in text:
            violations.append(
                f"{relative}: must not access removed global SceneTree::GetInstance()"
            )

    # P3-1b architecture guards:
    # 1. Play Mode runtime scene must own an independent SceneTree and never mount back onto Editor SceneTree.
    for root in (ROOT / "include/gobot", ROOT / "src/gobot"):
        for path in source_files(root, {".cpp", ".cc", ".hpp", ".h"}):
            text = path.read_text(encoding="utf-8")
            for forbidden_token in ("__ScenePlaySessionRuntime", "runtime_holder_", "runtime_holder_id_"):
                if forbidden_token in text:
                    violations.append(
                        f"{path.relative_to(ROOT)}: Play runtime scene must use an independent SceneTree "
                        f"(forbidden legacy token {forbidden_token!r})"
                    )

    # 2. Play physics must be driven directly via Editor::AdvancePlayPhysics, never via Editor SceneTree broadcast.
    main_cpp_text = (ROOT / "src/gobot/main/main.cpp").read_text(encoding="utf-8")
    if "SetPhysicsProcessDriver" in main_cpp_text:
        violations.append(
            "src/gobot/main/main.cpp: must not bind SetPhysicsProcessDriver onto the Editor SceneTree"
        )
    if "AdvancePlayPhysics(" not in main_cpp_text:
        violations.append(
            "src/gobot/main/main.cpp: Main::Iteration must route Play physics through Editor::AdvancePlayPhysics()"
        )

    editor_cpp_text = (ROOT / "src/gobot/editor/editor.cpp").read_text(encoding="utf-8")
    notif_match = re.search(
        r"void\s+Editor::NotificationCallBack\s*\([^)]*\)\s*\{(.*?)\n\}",
        editor_cpp_text,
        re.DOTALL,
    )
    if notif_match is None:
        violations.append("src/gobot/editor/editor.cpp: unable to locate Editor::NotificationCallBack()")
    elif "NotificationType::PhysicsProcess" in notif_match.group(1):
        violations.append(
            "src/gobot/editor/editor.cpp: Editor::NotificationCallBack must not handle NotificationType::PhysicsProcess "
            "(Play physics must only be driven through Editor::AdvancePlayPhysics)"
        )

    # 3. Viewport interaction state must track scene nodes by ObjectID rather than raw pointers.
    viewport_hdr_text = (ROOT / "include/gobot/editor/imgui/scene_view_3d_panel.hpp").read_text(encoding="utf-8")
    private_idx = viewport_hdr_text.find("private:")
    if private_idx != -1:
        private_block = viewport_hdr_text[private_idx:]
        for raw_member in ("Joint3D*", "Link3D*", "Node*", "Node3D*", "Robot3D*"):
            if raw_member in private_block:
                violations.append(
                    f"include/gobot/editor/imgui/scene_view_3d_panel.hpp: private interaction state must use "
                    f"ObjectID instead of raw pointer {raw_member!r}"
                )

    for root in (ROOT / "include/gobot", ROOT / "src/gobot"):
        for path in source_files(root, {".cpp", ".cc", ".hpp", ".h"}):
            for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                match = INCLUDE_RE.match(line)
                if match and (
                    match.group(1).startswith("luisa/")
                    or match.group(1).startswith("uipc/")
                    or match.group(1) in {"cuda.h", "cudaGL.h"}
                ):
                    violations.append(
                        f"{path.relative_to(ROOT)}:{line_number}: core engine includes optional "
                        f"Luisa/libuipc/CUDA implementation header {match.group(1)!r}"
                    )

    cmake_text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    luisa_cmake_text = (ROOT / "modules/luisa_renderer/CMakeLists.txt").read_text(
        encoding="utf-8"
    )
    for target_name in (
        "gobot_physics_core",
        "gobot_physics_scene_compile",
        "gobot_physics_ipc_compile",
        "gobot_physics_mujoco_compile",
        "gobot_simulation_core",
        "gobot_physics_mujoco_cpu",
        "gobot_resource_mjcf",
    ):
        if f"add_library({target_name} OBJECT" not in cmake_text:
            violations.append(
                f"CMakeLists.txt: missing isolated engine object target {target_name!r}"
            )
    if "option(GOB_BUILD_LUISA_RENDERER" not in cmake_text:
        violations.append("CMakeLists.txt: optional Luisa renderer build switch is missing")
    if "add_subdirectory(modules/luisa_renderer)" not in cmake_text:
        violations.append("CMakeLists.txt: optional Luisa renderer subdirectory is missing")
    if "add_library(gobot_luisa_renderer MODULE" not in luisa_cmake_text:
        violations.append("CMakeLists.txt: Luisa renderer is not isolated as a loadable module")
    libuipc_cmake = ROOT / "modules/libuipc_solver/CMakeLists.txt"
    if libuipc_cmake.is_file():
        libuipc_cmake_text = libuipc_cmake.read_text(encoding="utf-8")
        if "add_library(gobot_libuipc_solver MODULE" not in libuipc_cmake_text:
            violations.append(
                "modules/libuipc_solver/CMakeLists.txt: libuipc solver is not isolated as a loadable module"
            )
        props_match = re.search(
            r"set_target_properties\s*\(\s*gobot_libuipc_solver\b[^)]*PROPERTIES\b([^)]*)\)",
            libuipc_cmake_text,
            re.DOTALL,
        )
        props_body = props_match.group(1) if props_match else ""
        if (
            not re.search(r"\bCXX_VISIBILITY_PRESET\s+hidden\b", props_body)
            or not re.search(
                r"\bVISIBILITY_INLINES_HIDDEN\s+(?:YES|ON|TRUE)\b", props_body
            )
        ):
            violations.append(
                "modules/libuipc_solver/CMakeLists.txt: gobot_libuipc_solver must set "
                "CXX_VISIBILITY_PRESET hidden and VISIBILITY_INLINES_HIDDEN YES"
            )
    if "3rdparty/luisa_compute/src/py" in cmake_text:
        violations.append(
            "CMakeLists.txt: core Python bindings borrow an optional Luisa private include path"
        )
    if "dlpack::dlpack" not in cmake_text:
        violations.append(
            "CMakeLists.txt: core Python DLPack bindings lack an explicit DLPack target"
        )

    coal_cmake = ROOT / "modules/coal/CMakeLists.txt"
    if coal_cmake.is_file():
        coal_cmake_text = coal_cmake.read_text(encoding="utf-8")
        if "target_link_libraries(gobot_planning PUBLIC gobot_public_abi" not in coal_cmake_text:
            violations.append(
                "modules/coal/CMakeLists.txt: gobot_planning must link PUBLIC gobot_public_abi for Eigen/SIMD ABI alignment"
            )
        if "gobot_toppra" in coal_cmake_text and "gobot_public_abi" not in coal_cmake_text.split("add_library(gobot_toppra", 1)[-1]:
            violations.append(
                "modules/coal/CMakeLists.txt: gobot_toppra must link gobot_public_abi to match gobot_planning Eigen alignment"
            )
    coal_types_hdr = ROOT / "modules/coal/planning_types.hpp"
    if coal_types_hdr.is_file():
        if "static ThreadPool pool;" in coal_types_hdr.read_text(encoding="utf-8"):
            violations.append(
                "modules/coal/planning_types.hpp: ThreadPool::instance() must not be inline-defined in the header"
            )
    for path in source_files(ROOT / "modules/coal", {".hpp", ".h"}):
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            match = INCLUDE_RE.match(line)
            if not match:
                continue
            inc = match.group(1)
            if inc.startswith("tbb/") or inc in (
                "Eigen/Dense",
                "Eigen/Eigenvalues",
                "Eigen/Cholesky",
                "Eigen/SVD",
            ):
                violations.append(
                    f"{path.relative_to(ROOT)}:{line_number}: planning public header must not include {inc!r}"
                )

    example_specific_python_tokens = ("GO1_", "go1_rough_velocity")
    for path in source_files(ROOT / "python/gobot", {".py", ".pyi"}):
        text = path.read_text(encoding="utf-8")
        for token in example_specific_python_tokens:
            if token in text:
                violations.append(
                    f"{path.relative_to(ROOT)}: core Python package contains example-specific token {token!r}"
                )

    python_root = ROOT / "python"
    rl_common_root = python_root / "gobot/rl/common"
    forbidden_rl_common_prefixes = (
        "rsl_rl",
        "gobot.rl.training",
        "gobot.rl.locomotion",
        "gobot.rl.tracking",
        "gobot.rl.supermimic",
        "gobot.rl.motion_amp",
    )
    if rl_common_root.is_dir():
        for path in source_files(rl_common_root, {".py", ".pyi"}):
            package_parts = python_package_parts(path, python_root)
            for lineno, name in check_python_import_boundaries(
                path.read_text(encoding="utf-8"),
                package_parts=package_parts,
                forbidden_prefixes=forbidden_rl_common_prefixes,
                filename=str(path),
            ):
                violations.append(
                    f"{path.relative_to(ROOT)}:{lineno}: gobot.rl.common must not depend on {name!r}"
                )

    # Module-level dependency guards for gobot.rl.training:
    # - Shared infrastructure modules must never import any task package or task adapter.
    # - Only rsl_rl_loop.py (and explicit task adapters) may depend on rsl_rl.
    # - locomotion.py is explicitly classified as a locomotion task adapter.
    rl_training_root = python_root / "gobot/rl/training"
    if rl_training_root.is_dir():
        for path in source_files(rl_training_root, {".py", ".pyi"}):
            rel_name = path.relative_to(rl_training_root).as_posix()
            package_parts = python_package_parts(path, python_root)
            allowed_task = RL_TRAINING_TASK_ADAPTERS.get(rel_name)
            forbidden = rl_training_forbidden_prefixes(rel_name)
            for lineno, name in check_python_import_boundaries(
                path.read_text(encoding="utf-8"),
                package_parts=package_parts,
                forbidden_prefixes=forbidden,
                filename=str(path),
            ):
                role = (
                    f"gobot.rl.training task adapter {rel_name}"
                    if allowed_task is not None
                    else f"shared gobot.rl.training module {rel_name}"
                )
                violations.append(
                    f"{path.relative_to(ROOT)}:{lineno}: {role} must not depend on {name!r}"
                )

    # Task-package DAG guards (also block cross-task imports via gobot.rl.training task adapters).
    for task_pkg in RL_TASK_PACKAGES:
        short_name = task_pkg.rsplit(".", 1)[-1]
        pkg_root = python_root / "gobot/rl" / short_name
        if not pkg_root.is_dir():
            continue
        for path in source_files(pkg_root, {".py", ".pyi"}):
            rel_name = path.relative_to(pkg_root).as_posix()
            forbidden = rl_task_forbidden_prefixes(short_name, rel_name)
            package_parts = python_package_parts(path, python_root)
            for lineno, name in check_python_import_boundaries(
                path.read_text(encoding="utf-8"),
                package_parts=package_parts,
                forbidden_prefixes=forbidden,
                filename=str(path),
            ):
                violations.append(
                    f"{path.relative_to(ROOT)}:{lineno}: {short_name} must not depend on {name!r}"
                )

    if violations:
        print("Architecture dependency violations:")
        for violation in violations:
            print(f"- {violation}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
