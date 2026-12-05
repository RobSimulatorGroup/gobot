# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.
See `AGENTS.md` for architecture boundaries, simulation/RL direction, and development rules.

## Build

### Editable Python & Editor Workflow (default)

```bash
uv sync
uv run gobot_editor --path examples/go1
```

Rebuild and reinstall after C++ or CMake changes when using non-editor Python entry points:

```bash
uv sync --reinstall-package gobot --no-build-isolation-package gobot
```

### Standalone CPU CMake Build & Tests

Requires CMake 3.27+, Ninja, `xxd`, `patch`, a C++20 compiler, Python 3.10+, and system dev libraries (Eigen3, OpenGL/EGL, X11, uuid). See `doc/building.md` and `.github/workflows/ci.yml` for the full dependency list.

```bash
cmake -S . -B build/cpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$(command -v python3)" \
  -DGOB_BUILD_TESTS=ON \
  -DGOB_BUILD_LIBUIPC=OFF \
  -DGOB_BUILD_LUISA_RENDERER=OFF \
  -DGOB_BUILD_OPENUSD=OFF
cmake --build build/cpu --parallel "$(nproc)"
ctest --test-dir build/cpu --output-on-failure
```

Build outputs land in `build/cpu/libgobot.so` (engine library), `build/cpu/python/gobot/` (`_core*.so`, `libgobot_editor_runtime.so`, `gobot_editor`, and copied Python package files), and `build/cpu/tests/`.

### Key CMake Options

| Flag | Standalone Default | Purpose |
|------|--------------------|---------|
| `GOB_BUILD_TESTS` | OFF | Build C++ GoogleTest and Python CTest targets |
| `GOB_BUILD_MUJOCO` | ON | MuJoCo CPU physics backend and native batch runtime |
| `GOB_BUILD_COAL` | ON | Coal CPU collision detection and motion planning |
| `GOB_BUILD_SUPERDEX` | ON | Experimental unified SuperDex physics backend |
| `GOB_BUILD_ASSIMP` | ON | Assimp mesh importer |
| `GOB_BUILD_EGL` | ON | Headless EGL OpenGL rendering |
| `GOB_BUILD_LIBUIPC` | ON | CUDA IPC solver module |
| `GOB_BUILD_LUISA_RENDERER` | OFF (ON in Python builds) | Optional LuisaCompute CUDA viewport renderer |
| `GOB_BUILD_GSPLAT_INFERENCE` | ON | Gaussian Splatting inference (requires Luisa) |
| `GOB_BUILD_OPENUSD` | OFF (ON in Python builds) | Optional OpenUSD importer |

CPM-managed deps (`fmt`, `spdlog`, `magic_enum`, `cxxopts`, `nlohmann_json`, `dlpack`, `SDL2`) are fetched automatically.

## Tests

```bash
ctest --test-dir build/cpu --output-on-failure
ctest --test-dir build/cpu -R '^TestSceneCommand\.' --output-on-failure
```

- C++ tests use GoogleTest under `tests/{core,scene,physics,simulation,rendering,editor,main,planning,python}/`.
- Python tests live under `tests/python/` and run in isolated interpreters pointing at `<build>/python`.

## Architecture

The project builds four main native targets plus optional modules:
- `libgobot.so` — core engine shared library (`core`, `scene`, `physics`, `simulation`, `rendering`, `main`, `python_script_runner`)
- `gobot_python_bindings` — shared OBJECT library compiled once and linked into both `_core` and `gobot_editor_runtime`
- `gobot_python` (`python/gobot/_core*.so`) — pybind11 Python extension module
- `gobot_editor_runtime` (`libgobot_editor_runtime.so`) & `gobot_editor` — ImGui editor runtime and launcher executable
- Optional modules under `modules/` (`luisa_renderer`, `libuipc_solver`, `coal`)

### Source Layout

| Directory | Role |
|-----------|------|
| `src/gobot/core/` | Reflection (RTTR), `Object`/`ObjectDB`, `RefCounted`, RID, resource loaders/savers, project settings, string utils |
| `src/gobot/scene/` | `Node`/`Node3D` scene graph, robot/link/joint/sensor/terrain/deformable nodes, `PackedScene`, undo/redo commands |
| `src/gobot/physics/` | Backend-neutral physics interfaces, scene compilers (MuJoCo/IPC/SuperDex), joint controllers |
| `src/gobot/simulation/` | `SimulationServer`, deterministic stepping, async workers, batch locomotion runtime |
| `src/gobot/rendering/` | Backend-neutral render server, render products, debug draw, headless context |
| `src/gobot/drivers/` | OpenGL (via glad) and SDL2 window/input backends |
| `src/gobot/editor/` | ImGui editor panels, viewport renderer, `ScenePlaySession`, motion planning / IK tools |
| `src/gobot/main/` | `EngineContext` and engine lifecycle |
| `src/gobot/python/` | Embedded script runner (`PythonScriptRunner`) and pybind11 manual/reflected bindings |
| `python/gobot/` | Public Python package facade (`app`, `scene`, `physics`, `sim`, `render`, `rl`, `ipc`, `planning`, `terrain`) and `.pyi` stubs |

Public C++ headers mirror `src/gobot/` under `include/gobot/`.

### Key Design Patterns

- **Reflection via RTTR** — types are registered with `GOBOT_REGISTRATION` for serialization, inspector editing, and Python bindings.
- **Scene graph & serialization** — `Node` / `Node3D` own user scene state; `PackedScene` / `SceneState` serialize `.jscn` and `.jres`.
- **Resource system** — assets (meshes, textures, shaders, materials, scripts) are reference-counted (`Ref<T>`) resources backed by RIDs where rendered.
- **Shaders** — GLSL sources live in `shader/glsl/`; `GobotShaderCompile` generates headers into `shader/generated/` at build time.
- **Third-party submodules** — live in `3rdparty/` (`assimp`, `coal`, `gli`, `googletest`, `imgui`, `libuipc`, `luisa_compute`, `meshoptimizer`, `openusd`, `project_superdex`, `pybind11`, `rttr`, `stb`, etc.).
