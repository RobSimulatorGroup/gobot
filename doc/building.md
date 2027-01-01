# Build and test

For a published package, use `pip install gobot`. The workflows below require a
complete Git checkout. Dependency versions live in `pyproject.toml`,
`CMakeLists.txt`, and the pinned submodules.

## Editable Python development

Requirements: Linux, Python 3.10+, uv, Git, CMake 3.27+, Ninja, `patch`, `xxd`, a C++20
compiler, and system development libraries for Eigen, OpenGL/EGL, and X11.
Gobot enables the Coal planner by default and supplies its collision meshes in
memory. This build of Coal requires Eigen and builds without Assimp or Boost.
Default Python builds also need a CUDA Toolkit with `nvcc`; libuipc needs TBB and urdfdom
development packages. See the [CI workflow](../.github/workflows/ci.yml) for
the Ubuntu CPU dependency list and the [libuipc guide](libuipc_ipc.md) for CUDA
build requirements.

```bash
git clone https://github.com/RobSimulatorGroup/gobot.git
cd gobot
uv sync
uv run gobot_editor --path examples/go1
```

The build backend initializes pinned submodules and caches the LuisaCompute,
gsplat, and OpenUSD SDKs. The first build needs network access for uncached
dependencies. Later builds reuse them.

CUDA discovery searches standard Toolkit install locations even when `nvcc` is
not on `PATH`. For a custom installation, select it before running `uv sync`:

```bash
export CUDACXX=/path/to/cuda/bin/nvcc
uv sync
```

Python edits are live. The editable editor launcher runs an incremental native
build before starting. For other Python entry points, rebuild and reinstall
Gobot after C++ or CMake changes:

```bash
uv sync --reinstall-package gobot --no-build-isolation-package gobot
```

To launch the already installed native editor immediately, use:

```bash
uv run gobot_editor --no-rebuild
```

The normal launcher displays native build progress before opening the editor.

The default editor layout places Inspector above a bottom-right Physics/Tactile
tab group, with Physics selected first. **View → Reset Layout** restores this
arrangement.

After `uv sync`, `uv run gobot_editor` and `.venv/bin/gobot_editor` use the same
installation. Use that environment's launcher to keep Python, `_core`,
`libgobot`, and the editor consistent. Avoid mixing it with a standalone
build through `PYTHONPATH`.

## CMake builds and tests

A standalone build is separate from the editable installation. This CPU
configuration needs no CUDA Toolkit:

```bash
git submodule update --init --depth=1 \
  3rdparty/assimp 3rdparty/gli 3rdparty/googletest 3rdparty/imgui \
  3rdparty/meshoptimizer \
  3rdparty/pybind11 3rdparty/rttr 3rdparty/stb
git submodule update --init --recursive --depth=1 3rdparty/coal

python3 -m venv build/cpu-venv
source build/cpu-venv/bin/activate
python -m pip install 'cmake>=3.27' ninja \
  -r tests/python/requirements-cpu.txt

cmake -S . -B build/cpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$VIRTUAL_ENV/bin/python" \
  -DGOB_BUILD_TESTS=ON \
  -DGOB_BUILD_LIBUIPC=OFF \
  -DGOB_BUILD_LUISA_RENDERER=OFF \
  -DGOB_BUILD_OPENUSD=OFF
cmake --build build/cpu --parallel 4
ctest --test-dir build/cpu --output-on-failure
```

Python CTest cases load `build/cpu/python` in an isolated interpreter. They do
not use an older installed `_core`. Optional GPU tests skip when unavailable.
Rebuilding this tree does not update `.venv`; use the reinstall command above
when the installed editor or Python package needs the changes.
Run `deactivate` when finished with the CPU test environment.

## Optional features

| CMake option | Standalone default | Python build default | Details |
| --- | --- | --- | --- |
| `GOB_BUILD_MUJOCO` | ON | ON | [MuJoCo SDK and native batch](physics_mujoco_setup.md) |
| `GOB_BUILD_COAL` | ON | ON | CPU collision detection and motion planning |
| `GOB_BUILD_LIBUIPC` | ON | ON | [CUDA IPC solver](libuipc_ipc.md) |
| `GOB_BUILD_LUISA_RENDERER` | OFF | ON | [CUDA renderer](luisa_rendering_plan.md) |
| `GOB_BUILD_GSPLAT_INFERENCE` | ON | ON | [Gaussian rendering](gaussian_splatting.md), requires Luisa |
| `GOB_BUILD_OPENUSD` | OFF | ON | [USD importer](newton_openusd.md) |
| `GOB_ENABLE_X86_AVX2` | ON | ON | x86-64 AVX2/FMA baseline; set `OFF` for generic x86-64 CPUs (may mismatch pre-audited official G1 SuperMimic scene digests) |

Set CMake options with `-D<name>=OFF`. For an editable Python build, pass the
same option through uv, for example:

```bash
uv sync --reinstall-package gobot --no-build-isolation-package gobot \
  -C cmake.define.GOB_BUILD_OPENUSD=OFF
```

An explicit option remains in an existing CMake cache until reconfigured.
Python package dependencies still install as declared; disabling a native
module does not create a separate CPU-only wheel dependency set.

## Build a wheel

```bash
uv run --with build python -m build --wheel
uv pip install --force-reinstall dist/gobot-*.whl
```

The build backend prepares the native SDKs and bundles their required runtime
files. Wheel users need system EGL/OpenGL dispatch libraries and a compatible
NVIDIA driver for GPU features, but no SDK checkouts or CUDA compiler.

### Precision and wheel artifacts

Gobot builds exclusively in IEEE-754 double precision (`RealType = double`,
`build_real_precision = "f64"`) across standalone CMake builds, editable
installs, and official release wheels. There is a single official wheel artifact
per Python version; production read-only `SceneBundle` exports work directly out
of the default build without extra CMake precision flags.

GPU rendering (OpenGL/Luisa shaders and DLPack `RenderBuffer`) and
high-throughput RL batch buffers (`LocomotionBatchView`, `apply_link_poses`,
Warp/PyTorch batch tensors) remain explicitly `float32` at their boundaries.

Legacy `GOB_REAL_T_IS_DOUBLE` migration behavior:

- Passing `-DGOB_REAL_T_IS_DOUBLE=OFF` (or any non-truthy value), or
  reconfiguring an existing build directory whose `CMakeCache.txt` still holds
  `GOB_REAL_T_IS_DOUBLE=OFF`, fails at configure time with `FATAL_ERROR`. Clear
  the old build directory and reconfigure cleanly.
- Legacy scripts that still pass `-DGOB_REAL_T_IS_DOUBLE=ON` continue to
  configure with a CMake `DEPRECATION` warning; remove the flag when updating
  automation.
- Runtime inspection APIs (`gobot.get_build_real_precision()`,
  `gobot-scene-export info --json`, `gobot-bundle-run info --json`) remain
  available and report `build_real_precision == "f64"`,
  `is_double_precision_build == true`, and `real_t_bytes == 8`.

Python `dtype` migration notes (for callers upgrading from historical `f32`
builds):

- Authoritative scene/physics/kinematics arrays returned by
  `get_physics_state_view()`, `get_batch_robot_state()`,
  `get_runtime_pose_target()`, and pybind11 Eigen properties (`Node3D.position`,
  `scale`, etc.) now return `numpy.float64` (matching `python/gobot/_core.pyi`).
- Force-cast input setters (`set_batch_joint_*_targets`,
  `set_batch_link_velocities`, `set_runtime_pose_target`,
  `apply_deformable_vertices`) continue to accept both `numpy.float32` and
  `numpy.float64`.
- GPU/RL batch interfaces (`LocomotionBatchView`, `apply_link_poses`,
  `RenderBuffer(Float32)`, and Warp/PyTorch RL tensors) remain `float32`.
- Historical `f32`-authored `.jscn` scenes, `f32` preview Scene Bundles (via
  explicit `--allow-f32` / `allow_f32_preview=True`), and published official RL
  checkpoints remain supported.

## Scene Bundle Export CLI

Both `cmake --install --component python` and Python wheels install the native
`gobot/gobot_scene_export` binary alongside `libgobot.so`
(`INSTALL_RPATH=$ORIGIN`), and Python environments expose the
`gobot-scene-export` console script.

Prefer `gobot-scene-export` in Python environments (including `uv`, `pyenv`,
and `auditwheel`-repaired manylinux wheels):

```bash
gobot-scene-export info --json
gobot-scene-export verify-bundle --bundle /path/to/bundle
```

The console launcher resolves the active interpreter's `libpython` through
`sysconfig` and configures `LD_LIBRARY_PATH` / `LD_PRELOAD` only for the child
process without importing `gobot._core` or writing banner output to stdout or
stderr.

If you invoke `<prefix>/gobot/gobot_scene_export` directly instead of the
console script, ensure a compatible `libpython` is discoverable by the dynamic
linker (or set `LD_LIBRARY_PATH`).

For `auditwheel`-repaired manylinux wheels, `libgobot.so` may no longer declare
a direct dependency on `libpython`. Invoking the native executable directly may
therefore require `LD_PRELOAD` pointing to the matching Python shared library.
Setting `LD_LIBRARY_PATH` alone may be insufficient. The `gobot-scene-export`
console script handles this automatically.

Two optional environment variables override launcher discovery when needed:

- `GOBOT_PYTHON_LIBRARY`: explicit path to a `libpython` shared library file or
  directory.
- `GOBOT_SCENE_EXPORT_EXECUTABLE`: explicit path to a `gobot_scene_export`
  executable.

Precision contract:

- `info`, `export`, `validate`, `verify-bundle` (including `--against-project`),
  and `diff-bundles` operate in strict `f64` precision by default.
- Historical non-production `f32` preview bundles (`allow_f32_preview=true`) are
  rejected by default (`precision_mismatch`, exit code `1`) by strict `f64`
  consumers unless explicitly opted in with `--allow-f32`.

## Scene Bundle Runtime CLI & Headless Python Runtime

Both `cmake --install --component python` and Python wheels also install the
standalone headless runtime binary `gobot/gobot_bundle_run` alongside
`libgobot.so` (`INSTALL_RPATH=$ORIGIN`) and expose the `gobot-bundle-run`
console script:

```bash
gobot-bundle-run info --json
gobot-bundle-run verify --bundle /path/to/bundle
gobot-bundle-run run --bundle /path/to/bundle --steps 25 --pause-at 10 --reset-check --json-out run.json
```

Prefer `gobot-bundle-run` in Python environments (including `uv`, `pyenv`, and
`auditwheel`-repaired manylinux wheels). Just like `gobot-scene-export`, the
console launcher resolves the active interpreter's `libpython` through
`sysconfig` and sets `LD_LIBRARY_PATH` / `LD_PRELOAD` only for the child
process without importing `gobot._core` or emitting banner output.

If you invoke `<prefix>/gobot/gobot_bundle_run` directly on an
`auditwheel`-repaired manylinux wheel, `libgobot.so` may no longer declare a
direct dependency on `libpython`, so direct invocation may require `LD_PRELOAD`
pointing to the matching Python shared library in addition to `LD_LIBRARY_PATH`.
The `gobot-bundle-run` console script handles this automatically.

Optional launcher overrides:

- `GOBOT_PYTHON_LIBRARY`: explicit path to a `libpython` shared library file or
  directory.
- `GOBOT_BUNDLE_RUN_EXECUTABLE`: explicit path to a `gobot_bundle_run`
  executable.

Precision and backend contract:

- Both `gobot.SceneBundleRuntime` (Python) and `gobot_bundle_run` (CLI) run
  strict `f64` Scene Bundle v1 artifacts without a source project, Editor, or
  display server, and reject `f32` preview bundles by default
  (`precision_mismatch`) unless explicitly opted in (`allow_f32_preview=True`
  / `--allow-f32`).
- Builds compiled with `GOB_BUILD_MUJOCO=OFF` fail closed with
  `backend_unavailable` when executing physics verification or stepping.
