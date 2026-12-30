#!/usr/bin/env python3

from __future__ import annotations

import argparse
from email.parser import BytesParser
from pathlib import Path
import stat
import sys
from zipfile import ZipFile

from packaging.requirements import Requirement


REQUIRED_PAYLOAD = {
    "gobot/__init__.py",
    "gobot/gobot_editor",
    "gobot/gobot_scene_export",
    "gobot/gobot_bundle_run",
    "gobot/libgobot.so",
    "gobot/libgobot_editor_runtime.so",
    "gobot/libgobot_planning.so",
    "gobot/libcoal.so",
    "gobot/licenses/coal/LICENSE",
    "gobot/libgobot_libuipc_solver.so",
    "gobot/libgobot_luisa_renderer.so",
    "gobot/libuipc/Release/bin/libuipc_backend_cuda.so",
    "gobot/libuipc/Release/bin/libuipc_backend_none.so",
    "gobot/libuipc/Release/bin/libuipc_constitution.so",
    "gobot/libuipc/Release/bin/libuipc_core.so",
    "gobot/libuipc/Release/bin/libuipc_geometry.so",
    "gobot/libuipc/Release/bin/libuipc_io.so",
    "gobot/libuipc/Release/bin/libuipc_sanity_check.so",
    "gobot/luisa/libluisa-ast.so",
    "gobot/luisa/libluisa-backend-cuda.so",
    "gobot/luisa/libluisa-core.so",
    "gobot/luisa/libluisa-dsl.so",
    "gobot/luisa/libluisa-runtime.so",
    "gobot/luisa/libluisa-xir.so",
    "gobot/luisa/luisa_nvrtc",
    "gobot/licenses/dlpack/LICENSE",
    "gobot/licenses/gsplat_inference/LICENSE",
    "gobot/licenses/gsplat_inference/NOTICE",
    "gobot/licenses/libuipc/LICENSE",
    "gobot/licenses/libuipc/NOTICE",
    "gobot/licenses/mujoco/LICENSE",
    "gobot/licenses/mujoco/LICENSES_THIRD_PARTY.md",
    "gobot/openusd/lib/libtbb.so.12",
    "gobot/openusd/lib/libusd_plug.so",
    "gobot/openusd/lib/libusd_sdf.so",
    "gobot/openusd/lib/libusd_usd.so",
    "gobot/openusd/lib/libusd_usdGeom.so",
    "gobot/openusd/lib/libusd_usdShade.so",
    "gobot/openusd/lib/usd/plugInfo.json",
    "gobot/openusd/lib/usd/sdf/resources/plugInfo.json",
    "gobot/openusd/lib/usd/usdGeom/resources/generatedSchema.usda",
    "gobot/openusd/plugin/usd/plugInfo.json",
    "gobot/openusd/plugin/usd/usdShaders.so",
    "gobot/openusd/plugin/usd/usdShaders/resources/shaders/shaderDefs.usda",
    "gobot/openusd/share/licenses/oneTBB/LICENSE.txt",
    "gobot/openusd/share/licenses/OpenUSD/LICENSE.txt",
    "gobot/rl/__init__.py",
    "gobot/rl/locomotion/__init__.py",
    "gobot/rl/export.py",
    "gobot/rl/locomotion/presets.py",
    "gobot/rl/locomotion/eval/assessment.py",
    "gobot/rl/locomotion/eval/record.py",
    "gobot/rl/locomotion/eval/verify_export.py",
    "gobot/rl/locomotion/ops/status.py",
    "gobot/rl/locomotion/ops/package.py",
    "gobot/rl/locomotion/ops/evaluation_budget.py",
    "gobot/sim/providers/__init__.py",
    "gobot/sim/providers/newton.py",
    "gobot/examples/cartpole/project.gobot",
    "gobot/examples/cartpole/cartpole.jscn",
    "gobot/examples/cartpole/cartpole_task.py",
    "gobot/examples/cartpole/cartpole_swingup.py",
    "gobot/examples/cartpole/scripts/cartpole.py",
    "gobot/examples/gaussian_splatting/download_sample.py",
    "gobot/examples/gaussian_splatting/project.gobot",
    "gobot/examples/gaussian_splatting/deep_blending_playroom.gsplat",
    "gobot/examples/go1/policies/go1_velocity.onnx",
    "gobot/examples/panda_trajopt/scripts/play.py",
    "gobot/examples/panda_trajopt/scripts/plan.py",
    "gobot/examples/g1_track/prepare.py",
    "gobot/examples/g1_track/project.gobot",
    "gobot/examples/g1_track/world.jscn",
    "gobot/examples/g1_track/play.json",
    "gobot/examples/g1_track/play.py",
    "gobot/examples/g1_velocity/policies/g1_velocity.onnx",
    "gobot/examples/g1_velocity/policies/g1_velocity.onnx.manifest.json",
    "gobot/examples/g1_velocity/policies/g1_velocity.verification.json",
    "gobot_cli/editor.py",
    "gobot_cli/scene_export.py",
    "gobot_cli/bundle_run.py",
}
GO1_POLICY_PAYLOAD = {"gobot/examples/go1/policies/go1_velocity.onnx"}
REQUIRED_DEPENDENCIES = {
    "imageio",
    "imageio-ffmpeg",
    "mujoco",
    "mujoco-warp",
    "newton",
    "numpy",
    "nvidia-cublas-cu12",
    "nvidia-cuda-runtime-cu12",
    "nvidia-cusolver-cu12",
    "nvidia-cusparse-cu12",
    "nvidia-nvjitlink-cu12",
    "onnx",
    "onnxruntime",
    "rsl-rl-lib",
    "scipy",
    "tensorboard",
    "tensordict",
    "torch",
    "trimesh",
    "warp-lang",
}
EXTERNAL_GPU_LIBRARY_PREFIXES = (
    "libcuda",
    "libcublas",
    "libcusolver",
    "libcusparse",
    "libnvJitLink",
    "libEGL",
    "libGLdispatch",
    "libGLX",
    "libOpenGL",
    "libGL-",
    "libGL.so",
)


def normalized(name: str) -> str:
    return name.lower().replace("_", "-").replace(".", "-")


def verify_wheel(path: Path) -> list[str]:
    errors: list[str] = []
    with ZipFile(path) as wheel:
        names = set(wheel.namelist())
        missing_payload = sorted(REQUIRED_PAYLOAD - names)
        if missing_payload:
            errors.append("missing payload: " + ", ".join(missing_payload))
        packaged_go1_policies = {
            name
            for name in names
            if name.startswith("gobot/examples/go1/policies/") and not name.endswith("/")
        }
        unexpected_go1_policies = sorted(packaged_go1_policies - GO1_POLICY_PAYLOAD)
        if unexpected_go1_policies:
            errors.append(
                "contains non-release Go1 policies: " + ", ".join(unexpected_go1_policies)
            )
        for module in ("_core", "_coal_native"):
            if not any(name.startswith(f"gobot/{module}.") and name.endswith(".so") for name in names):
                errors.append(f"missing payload: gobot/{module}.<python-abi>.so")
        for executable_path in ("gobot/luisa/luisa_nvrtc", "gobot/gobot_scene_export", "gobot/gobot_bundle_run"):
            if executable_path in names:
                mode = wheel.getinfo(executable_path).external_attr >> 16
                if not mode & stat.S_IXUSR:
                    errors.append(f"{executable_path} is not executable")
        packaged_cache = sorted(name for name in names if "/luisa/.cache/" in name)
        if packaged_cache:
            errors.append("contains runtime shader cache files")
        packaged_gaussian_samples = sorted(
            name
            for name in names
            if name.startswith("gobot/examples/gaussian_splatting/assets/")
            and not name.endswith("/")
        )
        if packaged_gaussian_samples:
            errors.append(
                "contains downloaded Gaussian sample assets: "
                + ", ".join(packaged_gaussian_samples)
            )
        packaged_external_gpu_libraries = sorted(
            name
            for name in names
            if ".libs/" in name
            and Path(name).name.startswith(EXTERNAL_GPU_LIBRARY_PREFIXES)
        )
        if packaged_external_gpu_libraries:
            errors.append(
                "bundles external GPU libraries: "
                + ", ".join(packaged_external_gpu_libraries)
            )

        metadata_names = [name for name in names if name.endswith(".dist-info/METADATA")]
        if len(metadata_names) != 1:
            errors.append(f"expected one METADATA file, found {len(metadata_names)}")
        else:
            metadata = BytesParser().parsebytes(wheel.read(metadata_names[0]))
            requirements = map(Requirement, metadata.get_all("Requires-Dist", []))
            target = {"sys_platform": "linux", "platform_machine": "x86_64", "extra": ""}
            dependencies = {normalized(req.name) for req in requirements
                            if req.marker is None or req.marker.evaluate(target)}
            missing_dependencies = sorted(REQUIRED_DEPENDENCIES - dependencies)
            if missing_dependencies:
                errors.append(
                    "missing default dependencies: " + ", ".join(missing_dependencies)
                )
            extras = set(metadata.get_all("Provides-Extra", []))
            if extras != {"planning-sqp"}:
                errors.append(f"expected the planning-sqp extra, found {sorted(extras)}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify that Gobot release wheels contain the full CUDA renderer payload."
    )
    parser.add_argument("wheels", nargs="+", type=Path)
    args = parser.parse_args()

    failed = False
    for wheel in args.wheels:
        errors = verify_wheel(wheel)
        if errors:
            failed = True
            for error in errors:
                print(f"{wheel}: {error}", file=sys.stderr)
        else:
            print(f"{wheel}: full Gobot payload verified")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
