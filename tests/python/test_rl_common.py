"""Regression tests for ``gobot.rl.common`` primitives and compatibility exports."""

from __future__ import annotations

from datetime import timedelta
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gobot.rl.common import distributed as common_dist
from gobot.rl.common import io as common_io
from gobot.rl.common import motion_io
from gobot.rl.common import rotation_primitives as rp
from gobot.rl.common import rotations as rot
from gobot.rl.common import scene_utils


def _random_unit_quats(shape: tuple[int, ...], *, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn((*shape, 4), generator=gen, dtype=torch.float32)
    return q / q.norm(dim=-1, keepdim=True)


def test_rotation_primitives_non_unit_and_near_zero_and_180_degrees():
    q = _random_unit_quats((6,), seed=1)
    scaled = q * 2.75
    torch.testing.assert_close(rot.matrix_from_quat(scaled), rot.matrix_from_quat(q), atol=1e-6, rtol=1e-6)

    # Tracking's matrix() intentionally assumes unit quaternions; document the semantic difference.
    from gobot.rl.tracking.math import matrix as tracking_matrix

    torch.testing.assert_close(tracking_matrix(q), rot.matrix_from_quat(q), atol=1e-6, rtol=1e-6)
    assert not torch.allclose(tracking_matrix(scaled), rot.matrix_from_quat(scaled), atol=1e-2)

    # Near-zero vector normalization and near-zero angle axis-angle Taylor fallback.
    zero_vec = torch.zeros((3, 3), dtype=torch.float32)
    assert torch.isfinite(rot.normalize(zero_vec)).all()
    tiny_angles = torch.tensor([0.0, 1e-8, 1e-7, 1e-5], dtype=torch.float32)
    axes = torch.tensor([[1.0, 0.0, 0.0]] * 4, dtype=torch.float32)
    q_tiny = rot.quat_from_angle_axis(tiny_angles, axes)
    aa_tiny = rot.axis_angle_from_quat(q_tiny)
    assert torch.isfinite(aa_tiny).all()
    torch.testing.assert_close(aa_tiny[:, 0], tiny_angles, atol=1e-6, rtol=1e-4)

    # Zero angular velocity in quat_integrate remains finite and preserves quaternion.
    q_int = rot.quat_integrate(q, torch.zeros((6, 3), dtype=torch.float32), dt=0.02)
    assert torch.isfinite(q_int).all()
    torch.testing.assert_close(q_int, q, atol=1e-6, rtol=1e-6)

    # Exact 180-degree and near-180-degree rotations around cardinal and diagonal axes.
    diag = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32) / math.sqrt(3.0)
    axes_180 = torch.stack(
        [
            torch.tensor([1.0, 0.0, 0.0]),
            torch.tensor([0.0, 1.0, 0.0]),
            torch.tensor([0.0, 0.0, 1.0]),
            diag,
            diag,
        ]
    )
    angles_180 = torch.tensor([math.pi, math.pi, math.pi, math.pi, math.pi - 1e-4], dtype=torch.float32)
    q_180 = rot.quat_from_angle_axis(angles_180, axes_180)
    mats_180 = rot.matrix_from_quat(q_180)
    q_rt = rot.mat_to_quat(mats_180)
    assert torch.isfinite(q_rt).all()
    assert (q_rt[..., 0] >= 0.0).all()
    torch.testing.assert_close(rot.matrix_from_quat(q_rt), mats_180, atol=1e-5, rtol=1e-5)

    ident = torch.eye(3, dtype=torch.float32).expand_as(mats_180)
    err_mat = rot.rotation_error_magnitude(ident, mats_180)
    err_quat = rot.quat_error_magnitude(
        torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32).expand_as(q_180), q_180
    )
    assert torch.isfinite(err_mat).all()
    assert torch.isfinite(err_quat).all()
    torch.testing.assert_close(err_mat, angles_180, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(err_quat, angles_180, atol=1e-4, rtol=1e-4)


def test_rotation_broadcasting_and_non_contiguous_tensors():
    q_b1 = _random_unit_quats((4, 1), seed=2)
    vec_bl = torch.randn((4, 5, 3), dtype=torch.float32)
    rotated = rot.quat_rotate(q_b1, vec_bl)
    restored = rot.quat_rotate_inverse(q_b1, rotated)
    assert rotated.shape == (4, 5, 3)
    torch.testing.assert_close(restored, vec_bl, atol=1e-5, rtol=1e-5)

    mats = rot.matrix_from_quat(q_b1)  # (4, 1, 3, 3)
    expected = torch.einsum("...ij,...j->...i", mats, vec_bl)
    torch.testing.assert_close(rotated, expected, atol=1e-5, rtol=1e-5)

    # Broadcast vector (3,) against batched quaternions (4, 5, 4).
    q_bl = _random_unit_quats((4, 5), seed=3)
    gravity = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32)
    proj = rot.quat_rotate_inverse(q_bl, gravity)
    assert proj.shape == (4, 5, 3)
    expected_proj = torch.einsum("...ji,...j->...i", rot.matrix_from_quat(q_bl), gravity.expand(4, 5, 3))
    torch.testing.assert_close(proj, expected_proj, atol=1e-5, rtol=1e-5)

    # Non-contiguous transposed and strided inputs.
    q_nc = _random_unit_quats((6, 4), seed=4).transpose(0, 1)[::2]
    v_nc = torch.randn((6, 4, 3), dtype=torch.float32).transpose(0, 1)[::2]
    assert not q_nc.is_contiguous()
    assert not v_nc.is_contiguous()

    m_nc = rot.matrix_from_quat(q_nc)
    q_back = rot.mat_to_quat(m_nc)
    torch.testing.assert_close(rot.matrix_from_quat(q_back), m_nc, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        rot.quat_apply(q_nc, v_nc), rot.quat_rotate(q_nc, v_nc), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        rot.quat_apply_inverse(q_nc, v_nc), rot.quat_rotate_inverse(q_nc, v_nc), atol=1e-5, rtol=1e-5
    )
    assert rot.quat_to_rot6d(q_nc).shape == (2, 6, 6)
    torch.testing.assert_close(
        rot.quat_mul(q_nc, rot.quat_inv(q_nc)),
        torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32).expand_as(q_nc),
        atol=1e-5,
        rtol=1e-5,
    )
    a_nc = torch.randn((4, 3, 3), dtype=torch.float32).transpose(1, 2)
    b_nc = torch.randn((4, 3, 3), dtype=torch.float32).transpose(1, 2)
    assert not a_nc.is_contiguous()
    torch.testing.assert_close(rot.small_matmul(a_nc, b_nc), a_nc @ b_nc, atol=1e-5, rtol=1e-5)


def test_rotation_autograd_gradients_and_torch_compile():
    # Include identity (0 deg), general, and near-180 deg rotations to stress singularities.
    axes = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, -2.0, 3.0],
        ],
        dtype=torch.float32,
    )
    angles = torch.tensor([0.0, 0.7, math.pi - 1e-3, 2.1], dtype=torch.float32, requires_grad=True)
    vec = torch.randn((4, 3), dtype=torch.float32, requires_grad=True)
    omega = torch.tensor(
        [[0.0, 0.0, 0.0], [0.2, -0.3, 0.5], [-0.1, 0.4, -0.2], [1.0, 0.0, 0.0]],
        dtype=torch.float32,
        requires_grad=True,
    )

    q = rot.quat_from_angle_axis(angles, axes)
    m = rot.matrix_from_quat(q)
    q_next = rot.quat_integrate(q, omega, dt=0.02)
    m_next = rot.matrix_from_quat(q_next)
    rot6d = rot.quat_to_rot6d(q_next)
    q_mat = rot.mat_to_quat(m_next)
    v_rot = rot.quat_rotate(q_next, vec) + rot.quat_rotate_inverse(q_mat, vec)
    err = rot.rotation_error_magnitude(m, m_next) + rot.rotation_error_magnitude(m, m)

    loss = v_rot.pow(2).sum() + rot6d.pow(2).sum() + err.sum()
    loss.backward()
    assert angles.grad is not None and torch.isfinite(angles.grad).all()
    assert vec.grad is not None and torch.isfinite(vec.grad).all()
    assert omega.grad is not None and torch.isfinite(omega.grad).all()

    # torch.compile forward + backward coverage:
    # 1) Mixed graph (calling @torch.jit.script primitives + pure ops) under eager and aot_eager.
    def composite(q_in: torch.Tensor, v_in: torch.Tensor, yaw_in: torch.Tensor) -> torch.Tensor:
        q_yaw = rot.quat_from_yaw(rot.wrap_to_pi(yaw_in))
        m1 = rot.matrix_from_quat(q_in)
        m2 = rot.matrix_from_quat(q_yaw)
        prod = rot.small_matmul(m1, m2)
        q_out = rot.mat_to_quat(prod)
        return rot.quat_rotate(q_out, v_in) + rot.quat_rotate_inverse(q_yaw, v_in)

    q_sample = _random_unit_quats((5,), seed=7)
    v_sample = torch.randn((5, 3), dtype=torch.float32)
    yaw_sample = torch.tensor([-4.0, -1.0, 0.0, 2.5, 7.0], dtype=torch.float32)
    eager_out = composite(q_sample, v_sample, yaw_sample)

    compiled_eager = torch.compile(composite, backend="eager")
    torch.testing.assert_close(compiled_eager(q_sample, v_sample, yaw_sample), eager_out, atol=1e-6, rtol=1e-6)

    compiled_aot = torch.compile(composite, backend="aot_eager")
    q_aot = q_sample.clone().detach().requires_grad_(True)
    v_aot = v_sample.clone().detach().requires_grad_(True)
    yaw_aot = yaw_sample.clone().detach().requires_grad_(True)
    aot_out = compiled_aot(q_aot, v_aot, yaw_aot)
    torch.testing.assert_close(aot_out, eager_out, atol=1e-6, rtol=1e-6)
    aot_out.pow(2).sum().backward()
    assert q_aot.grad is not None and torch.isfinite(q_aot.grad).all()
    assert v_aot.grad is not None and torch.isfinite(v_aot.grad).all()
    assert yaw_aot.grad is not None and torch.isfinite(yaw_aot.grad).all()

    # 2) Pure-Python common.rotations ops under the default torch.compile backend (fullgraph=True),
    # verifying both forward parity and compiled backward pass.
    def pure_composite(
        q_in: torch.Tensor, v_in: torch.Tensor, yaw_in: torch.Tensor, mat_in: torch.Tensor
    ) -> torch.Tensor:
        q_yaw = rot.quat_from_yaw(rot.wrap_to_pi(yaw_in))
        prod = rot.small_matmul(mat_in, mat_in.transpose(-1, -2))
        err = rot.rotation_error_magnitude(mat_in, prod)
        q_mat = rot.mat_to_quat(mat_in)
        rotated = rot.quat_rotate(q_in, v_in) + rot.quat_rotate_inverse(q_yaw, v_in)
        return rotated + rot.quat_rotate(q_mat, v_in) + err.unsqueeze(-1)

    mat_sample = rot.matrix_from_quat(q_sample).detach()
    pure_eager = pure_composite(q_sample, v_sample, yaw_sample, mat_sample)
    compiled_default = torch.compile(pure_composite, fullgraph=True)

    q_c = q_sample.clone().detach().requires_grad_(True)
    v_c = v_sample.clone().detach().requires_grad_(True)
    yaw_c = yaw_sample.clone().detach().requires_grad_(True)
    mat_c = mat_sample.clone().detach().requires_grad_(True)
    default_out = compiled_default(q_c, v_c, yaw_c, mat_c)
    torch.testing.assert_close(default_out, pure_eager, atol=1e-5, rtol=1e-5)
    default_out.pow(2).sum().backward()
    assert q_c.grad is not None and torch.isfinite(q_c.grad).all()
    assert v_c.grad is not None and torch.isfinite(v_c.grad).all()
    assert yaw_c.grad is not None and torch.isfinite(yaw_c.grad).all()
    assert mat_c.grad is not None and torch.isfinite(mat_c.grad).all()


def test_xyzw_motion_amp_convention_and_reexports(monkeypatch):
    from gobot.rl.locomotion import math as loco_math
    from gobot.rl.locomotion import motion as loco_motion
    from gobot.rl.locomotion import scene as loco_scene
    from gobot.rl.locomotion import training as loco_training
    from gobot.rl.motion_amp import rotations as amp_rot
    from gobot.rl.supermimic import evaluate as sm_eval
    from gobot.rl.supermimic import geometry as sm_geom
    from gobot.rl.supermimic import rotation_primitives as sm_rp
    from gobot.rl.supermimic import rotations as sm_rot
    from gobot.rl.supermimic import training as sm_training

    # motion_amp uses XYZW; verify exact match with WXYZ matrix_from_quat.
    q_wxyz = _random_unit_quats((4,), seed=11)
    q_xyzw = q_wxyz[..., (1, 2, 3, 0)]
    torch.testing.assert_close(amp_rot.quat_to_matrix(q_xyzw), rot.matrix_from_quat(q_wxyz), atol=1e-6, rtol=1e-6)

    # Compatibility re-export identity and keyword-argument checks.
    assert sm_rp.matrix_from_quat is rp.matrix_from_quat
    assert sm_rot.quat_integrate is rot.quat_integrate
    assert sm_geom.mat_to_quat is rot.mat_to_quat
    assert loco_math.find_node_by_name is scene_utils.find_node_by_name
    assert loco_math.quaternion_to_yaw is rot.quaternion_to_yaw
    assert loco_math.quaternion_from_yaw is rot.quaternion_from_yaw
    assert loco_scene.joint_gain_array is scene_utils.joint_gain_array
    assert loco_training.atomic_json is common_io.atomic_json

    vec_b = torch.randn((4, 3, 3), dtype=torch.float32)
    expected_inv = rot.quat_rotate_inverse(q_wxyz[:, None], vec_b)
    torch.testing.assert_close(
        loco_motion.quat_inverse_apply(q_wxyz[:, None], vec_b), expected_inv, atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(
        loco_motion.quat_inverse_apply(q=q_wxyz[:, None], vector=vec_b), expected_inv, atol=1e-6, rtol=1e-6
    )

    # Both SuperMimic evaluation and training source provenance track relocated common modules.
    expected_common_modules = (
        "gobot.rl.common.io",
        "gobot.rl.common.motion_io",
        "gobot.rl.common.rotation_primitives",
        "gobot.rl.common.rotations",
    )
    eval_sources = sm_eval.shared_sources()
    train_sources = sm_training.source_identity()
    for module_name in expected_common_modules:
        assert module_name in eval_sources and len(eval_sources[module_name]) == 64
        assert module_name in train_sources and len(train_sources[module_name]) == 64
    assert "gobot.rl.common.distributed" in train_sources
    assert len(train_sources["gobot.rl.common.distributed"]) == 64

    # Modifying a common implementation's digest must change SuperMimic's training signature.
    baseline_sig = hashlib.sha256(json.dumps(train_sources, sort_keys=True).encode()).hexdigest()
    real_digest = sm_training.digest
    rotations_path = Path(rot.__file__).resolve()
    distributed_path = Path(common_dist.__file__).resolve()

    for target_module, target_path in (
        ("gobot.rl.common.rotations", rotations_path),
        ("gobot.rl.common.distributed", distributed_path),
    ):
        def perturbed_digest(path, _target=target_path):
            if Path(path).resolve() == _target:
                return "0" * 64
            return real_digest(path)

        monkeypatch.setattr(sm_training, "digest", perturbed_digest)
        perturbed_sources = sm_training.source_identity()
        perturbed_sig = hashlib.sha256(json.dumps(perturbed_sources, sort_keys=True).encode()).hexdigest()
        assert perturbed_sources[target_module] == "0" * 64
        assert perturbed_sig != baseline_sig


def test_python_import_boundary_checker_positive_and_negative():
    checker_path = Path(__file__).resolve().parents[1] / "architecture" / "test_dependency_boundaries.py"
    spec = importlib.util.spec_from_file_location("_gobot_dep_boundaries", checker_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    common_pkg = ("gobot", "rl", "common")
    common_forbidden = (
        "rsl_rl",
        "gobot.rl.training",
        "gobot.rl.locomotion",
        "gobot.rl.tracking",
        "gobot.rl.supermimic",
        "gobot.rl.motion_amp",
    )

    allowed = "\n".join(
        [
            "import torch",
            "from . import rotations",
            "from .. import PolicyManifest",
            "from gobot.rl import ActionSpec",
        ]
    )
    assert (
        mod.check_python_import_boundaries(
            allowed, package_parts=common_pkg, forbidden_prefixes=common_forbidden
        )
        == []
    )

    for snippet, expected_target in (
        ("from gobot.rl import locomotion", "gobot.rl.locomotion"),
        ("from ...rl import locomotion", "gobot.rl.locomotion"),
        ("from .. import tracking", "gobot.rl.tracking"),
        ("from ..supermimic.rotation_primitives import matrix_from_quat", "gobot.rl.supermimic.rotation_primitives"),
        ("import rsl_rl.utils", "rsl_rl.utils"),
        ("from gobot.rl.training import workflow", "gobot.rl.training"),
    ):
        hits = mod.check_python_import_boundaries(
            snippet, package_parts=common_pkg, forbidden_prefixes=common_forbidden
        )
        assert any(target == expected_target for _, target in hits), (snippet, hits)

    amp_pkg = ("gobot", "rl", "motion_amp")
    amp_forbidden = mod.rl_task_forbidden_prefixes("motion_amp", "training.py")
    for snippet, expected_target in (
        ("from gobot.rl import supermimic", "gobot.rl.supermimic"),
        ("from ...rl import supermimic", "gobot.rl.supermimic"),
        ("from .. import supermimic", "gobot.rl.supermimic"),
        ("import gobot.rl.supermimic.rotations", "gobot.rl.supermimic.rotations"),
        ("from gobot.rl.locomotion.training import snapshot_sources", "gobot.rl.locomotion.training"),
        ("from ..locomotion import logger", "gobot.rl.locomotion"),
        ("from gobot.rl.training import locomotion", "gobot.rl.training.locomotion"),
        ("from ..training.locomotion import LocomotionTrainConfig", "gobot.rl.training.locomotion"),
    ):
        hits = mod.check_python_import_boundaries(
            snippet,
            package_parts=amp_pkg,
            forbidden_prefixes=amp_forbidden,
        )
        assert any(target == expected_target for _, target in hits), (snippet, hits)

    # Module-level training boundaries: shared training modules forbid all task packages,
    # task adapters (e.g. gobot.rl.training.locomotion), and rsl_rl (except rsl_rl_loop.py),
    # while training/locomotion.py is allowed to import gobot.rl.locomotion.
    training_pkg = ("gobot", "rl", "training")
    shared_training_forbidden = mod.rl_training_forbidden_prefixes("artifacts.py")
    assert (
        mod.check_python_import_boundaries(
            "from gobot.rl.common.io import atomic_json\nfrom .workflow import TrainingSpec\n",
            package_parts=training_pkg,
            forbidden_prefixes=shared_training_forbidden,
        )
        == []
    )
    for snippet, expected_target in (
        ("from gobot.rl import locomotion", "gobot.rl.locomotion"),
        ("from .. import tracking", "gobot.rl.tracking"),
        ("from ...rl.motion_amp import training", "gobot.rl.motion_amp"),
        ("from rsl_rl.utils import check_nan", "rsl_rl.utils"),
        ("from . import locomotion", "gobot.rl.training.locomotion"),
        ("from .locomotion import LocomotionTrainConfig", "gobot.rl.training.locomotion"),
        ("from gobot.rl.training import locomotion", "gobot.rl.training.locomotion"),
        ("import gobot.rl.training.locomotion", "gobot.rl.training.locomotion"),
    ):
        hits = mod.check_python_import_boundaries(
            snippet, package_parts=training_pkg, forbidden_prefixes=shared_training_forbidden
        )
        assert any(target == expected_target for _, target in hits), (snippet, hits)

    # rsl_rl_loop.py may import rsl_rl but still forbids task adapters and task packages.
    rsl_loop_forbidden = mod.rl_training_forbidden_prefixes("rsl_rl_loop.py")
    assert (
        mod.check_python_import_boundaries(
            "from rsl_rl.utils import check_nan\n",
            package_parts=training_pkg,
            forbidden_prefixes=rsl_loop_forbidden,
        )
        == []
    )
    hits = mod.check_python_import_boundaries(
        "from . import locomotion",
        package_parts=training_pkg,
        forbidden_prefixes=rsl_loop_forbidden,
    )
    assert any(target == "gobot.rl.training.locomotion" for _, target in hits)

    loco_adapter_forbidden = mod.rl_training_forbidden_prefixes("locomotion.py")
    assert (
        mod.check_python_import_boundaries(
            "from gobot.rl.locomotion.experiment import RunConfig\nfrom ..locomotion.training import run\n",
            package_parts=training_pkg,
            forbidden_prefixes=loco_adapter_forbidden,
        )
        == []
    )
    hits = mod.check_python_import_boundaries(
        "from .. import tracking",
        package_parts=training_pkg,
        forbidden_prefixes=loco_adapter_forbidden,
    )
    assert any(target == "gobot.rl.tracking" for _, target in hits)

    # Task packages cannot bypass DAG via another task's training adapter, while locomotion may use its own.
    assert (
        mod.check_python_import_boundaries(
            "from gobot.rl.training.locomotion import training_spec\n",
            package_parts=("gobot", "rl", "locomotion"),
            forbidden_prefixes=mod.rl_task_forbidden_prefixes("locomotion", "presets.py"),
        )
        == []
    )
    hits = mod.check_python_import_boundaries(
        "from gobot.rl.training import locomotion",
        package_parts=("gobot", "rl", "tracking"),
        forbidden_prefixes=mod.rl_task_forbidden_prefixes("tracking", "training.py"),
    )
    assert any(target == "gobot.rl.training.locomotion" for _, target in hits)

    # PR 3 closes the last task-package exception: tracking/distributed.py cannot import locomotion.
    assert not hasattr(mod, "RL_TASK_PACKAGE_EXCEPTIONS")
    hits = mod.check_python_import_boundaries(
        "from gobot.rl.locomotion.distributed import DistributedTraining",
        package_parts=("gobot", "rl", "tracking"),
        forbidden_prefixes=mod.rl_task_forbidden_prefixes("tracking", "distributed.py"),
    )
    assert any(target == "gobot.rl.locomotion.distributed" for _, target in hits)

    # gobot.rl.training.distributed is a shared training module (forbids rsl_rl, tasks, adapters).
    dist_training_forbidden = mod.rl_training_forbidden_prefixes("distributed.py")
    assert (
        mod.check_python_import_boundaries(
            "import torch.distributed as dist\nfrom gobot.rl.common.distributed import parse_torchrun_env\n",
            package_parts=training_pkg,
            forbidden_prefixes=dist_training_forbidden,
        )
        == []
    )
    for snippet, expected_target in (
        ("from rsl_rl.utils import check_nan", "rsl_rl.utils"),
        ("from gobot.rl.locomotion import training", "gobot.rl.locomotion"),
        ("from . import locomotion", "gobot.rl.training.locomotion"),
    ):
        hits = mod.check_python_import_boundaries(
            snippet, package_parts=training_pkg, forbidden_prefixes=dist_training_forbidden
        )
        assert any(target == expected_target for _, target in hits), (snippet, hits)


def test_io_and_motion_io_primitives(tmp_path):
    target = tmp_path / "report.json"
    common_io.atomic_json(target, {"b": 2, "a": 1})
    assert json.loads(target.read_text()) == {"a": 1, "b": 2}
    assert not target.with_suffix(".json.tmp").exists()

    blob = tmp_path / "payload.bin"
    raw = b"gobot-motion-archive-" * 100
    blob.write_bytes(raw)
    expected_sha = hashlib.sha256(raw).hexdigest()
    assert common_io.sha256_file(blob, chunk_size=17) == expected_sha
    assert motion_io.sha256_file(blob) == expected_sha

    assert common_io.sha256_json({"b": 1, "a": 2}) == common_io.sha256_json({"a": 2, "b": 1})
    with pytest.raises(ValueError):
        common_io.sha256_json({"x": float("nan")})

    # validate_unique_names accepts iterables/ndarrays, rejects strings, duplicates, empties.
    assert motion_io.validate_unique_names(["j0", "j1"]) == ("j0", "j1")
    assert motion_io.validate_unique_names(np.array(["a", "b"])) == ("a", "b")
    assert motion_io.validate_unique_names((n for n in ("x", "y"))) == ("x", "y")
    for bad in ("abc", b"abc", ["a", "a"], ["a", ""], [1, 2]):
        with pytest.raises(ValueError):
            motion_io.validate_unique_names(bad, label="joint_names")
    with pytest.raises(ValueError):
        motion_io.validate_unique_names([], label="joint_names", require_nonempty=True)

    assert motion_io.resolve_name_indices(["b", "a", "c"], ["c", "a"]) == [2, 1]
    with pytest.raises(ValueError, match="missing motion names"):
        motion_io.resolve_name_indices(["a"], ["a", "missing"])

    arr = motion_io.validate_finite_array([[1, 2], [3, 4]], (2, 2), label="vals", dtype=np.float32)
    assert arr.dtype == np.float32
    with pytest.raises(ValueError, match="vals"):
        motion_io.validate_finite_array([[1.0, float("nan")]], (1, 2), label="vals")

    unit_q = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    before = unit_q.copy()
    motion_io.validate_unit_quaternions(unit_q, label="body_quat_w")
    np.testing.assert_array_equal(unit_q, before)
    with pytest.raises(ValueError, match="unit wxyz"):
        motion_io.validate_unit_quaternions(np.array([[2.0, 0.0, 0.0, 0.0]], dtype=np.float32))


def test_scene_utils_primitives():
    leaf = SimpleNamespace(name="hip", type="Joint3D", children=())
    robot = SimpleNamespace(name="g1", type="Robot3D", children=(leaf,), find=lambda n: None)
    root = SimpleNamespace(name="World", type="Node3D", children=(robot,), find=lambda n: None)

    assert [n.name for n in scene_utils.iter_nodes(root)] == ["World", "g1", "hip"]
    assert scene_utils.node_names_by_type(root, "Joint3D") == ["hip"]
    assert scene_utils.find_node_by_name(root, "hip") is leaf
    assert scene_utils.find_node_by_name(root, "missing") is None
    assert scene_utils.find_robot_node(root, "g1") is robot
    with pytest.raises(RuntimeError, match="no robot named"):
        scene_utils.find_robot_node(root, "absent")

    terrain = SimpleNamespace(
        generator_config={"properties": {"seed": 7}},
        spawn_origins=[[1.0, 2.0, 0.5]],
    )
    assert scene_utils.terrain_generator_config(terrain) == {"seed": 7}
    np.testing.assert_array_equal(
        scene_utils.terrain_spawn_origins(terrain), np.array([[1.0, 2.0, 0.5]], dtype=np.float64)
    )
    np.testing.assert_array_equal(
        scene_utils.terrain_spawn_origins(SimpleNamespace(spawn_origins=[])),
        np.zeros((1, 3), dtype=np.float64),
    )

    np.testing.assert_array_equal(scene_utils.joint_gain_array(10.0, 3), np.array([10.0, 10.0, 10.0], np.float32))
    np.testing.assert_array_equal(scene_utils.joint_gain_array([1, 2], 2), np.array([1.0, 2.0], np.float32))
    with pytest.raises(ValueError):
        scene_utils.joint_gain_array([1.0, 2.0], 3)

    state = {"iterations": 10}
    ctx = SimpleNamespace(
        get_mujoco_solver_settings=lambda: dict(state),
        set_mujoco_solver_settings=lambda updated: state.update(updated),
    )
    scene_utils.apply_mujoco_solver_settings(ctx, {"ls_iterations": 20})
    assert state == {"iterations": 10, "ls_iterations": 20}


def test_prepare_robot_scene_and_velocity_adapter():
    import gobot
    from gobot.rl.locomotion.scene import prepare_velocity_scene

    joints = {
        "hip": SimpleNamespace(name="hip"),
        "knee": SimpleNamespace(name="knee"),
    }
    robot = SimpleNamespace(
        name="g1",
        type="Robot3D",
        children=tuple(joints.values()),
        find=lambda name: joints.get(name),
    )
    terrain = SimpleNamespace(name="Terrain", generation_error="")
    bad_terrain = SimpleNamespace(name="BadTerrain", generation_error="heightfield failed")
    root = SimpleNamespace(
        name="World",
        type="Node3D",
        children=(robot,),
        find=lambda name: {
            "g1": robot,
            "Terrain": terrain,
            "BadTerrain": bad_terrain,
        }.get(name),
    )

    calls = []
    solver_state = {"iterations": 4}
    ctx = SimpleNamespace(
        root=root,
        fixed_time_step=0.0,
        set_project_path=lambda path: calls.append(("project", path)),
        load_scene=lambda path: calls.append(("load", path)),
        set_default_joint_gains=lambda gains: calls.append(("default_gains", gains)),
        get_mujoco_solver_settings=lambda: dict(solver_state),
        set_mujoco_solver_settings=lambda updated: solver_state.update(updated),
    )

    out_ctx, out_robot, out_terrain = scene_utils.prepare_robot_scene(
        project_path=".",
        scene_path="res://world.jscn",
        robot_name="g1",
        physics_dt=0.005,
        joint_names=("hip", "knee"),
        kp=(120.0, 80.0),
        kd=(4.0, 2.0),
        effort_limit=(50.0, 40.0),
        armature=(0.01, 0.02),
        velocity_limit=(20.0, 15.0),
        solver_settings={"iterations": 10},
        terrain_node_path="Terrain",
        context=ctx,
        load_scene=True,
    )
    assert out_ctx is ctx
    assert out_robot is robot
    assert out_terrain is terrain
    assert ctx.fixed_time_step == pytest.approx(0.005)
    assert solver_state["iterations"] == 10
    assert calls[0][0] == "project"
    assert calls[1] == ("load", "res://world.jscn")
    assert calls[2] == (
        "default_gains",
        {
            "position_stiffness": 120.0,
            "velocity_damping": 4.0,
            "integral_gain": 0.0,
            "integral_limit": 0.0,
        },
    )
    assert joints["hip"].drive_mode == gobot.JointDriveMode.Position
    assert joints["hip"].drive_stiffness == pytest.approx(120.0)
    assert joints["knee"].drive_damping == pytest.approx(2.0)
    assert joints["knee"].force_lower_limit == pytest.approx(-40.0)
    assert joints["knee"].force_upper_limit == pytest.approx(40.0)

    # load_scene=False and terrain_node_path=None skip scene reload and terrain validation.
    calls.clear()
    _, _, no_terrain = scene_utils.prepare_robot_scene(
        project_path=".",
        scene_path="res://world.jscn",
        robot_name="g1",
        physics_dt=0.005,
        joint_names=("hip",),
        kp=50.0,
        kd=2.0,
        effort_limit=(30.0,),
        armature=(0.01,),
        velocity_limit=(10.0,),
        terrain_node_path=None,
        context=ctx,
        load_scene=False,
    )
    assert no_terrain is None
    assert not any(tag == "load" for tag, _ in calls)

    with pytest.raises(RuntimeError, match="missing or invalid terrain"):
        scene_utils.prepare_robot_scene(
            project_path=".",
            scene_path="res://world.jscn",
            robot_name="g1",
            physics_dt=0.005,
            joint_names=("hip",),
            kp=50.0,
            kd=2.0,
            effort_limit=(30.0,),
            armature=(0.01,),
            velocity_limit=(10.0,),
            terrain_node_path="BadTerrain",
            context=ctx,
            load_scene=False,
        )

    with pytest.raises(ValueError, match="velocity task requires a robot profile"):
        prepare_velocity_scene(SimpleNamespace(robot=None), context=ctx)


def test_training_artifacts_snapshot_sources(tmp_path):
    from gobot.rl.locomotion import training as loco_training
    from gobot.rl.training.artifacts import snapshot_sources

    assert loco_training.snapshot_sources is snapshot_sources

    project_dir = tmp_path / "project"
    project_dir.mkdir()
    (project_dir / "world.jscn").write_text('{"__VERSION__": 1}\n')
    (project_dir / "notes.txt").write_text("ignored non-source file\n")
    extra = tmp_path / "custom_task.py"
    extra.write_text("TASK = 'demo'\n")

    # Place output inside project_dir to confirm snapshot_sources excludes its own output dir.
    out_dir = project_dir / "run_out"
    digest_a = snapshot_sources(out_dir, project_dir, source_files=(extra,))
    assert len(digest_a) == 64
    assert (out_dir / "sources.sha256").read_text().strip() == digest_a

    with tarfile.open(out_dir / "sources.tar.gz", "r:gz") as archive:
        names = set(archive.getnames())

    assert "python/gobot/rl/training/artifacts.py" in names
    assert "python/gobot/rl/common/rotations.py" in names
    assert "project/world.jscn" in names
    assert "project/notes.txt" not in names
    assert "task_sources/0/custom_task.py" in names
    assert not any(name.startswith("project/run_out/") for name in names)

    # Identical inputs produce identical digest; mutating a project file changes the digest.
    out_dir_b = tmp_path / "run_out_b"
    digest_b = snapshot_sources(out_dir_b, project_dir, source_files=(extra,))
    assert digest_b == digest_a

    (project_dir / "world.jscn").write_text('{"__VERSION__": 1, "edited": true}\n')
    digest_c = snapshot_sources(tmp_path / "run_out_c", project_dir, source_files=(extra,))
    assert digest_c != digest_a

    with pytest.raises(FileNotFoundError):
        snapshot_sources(tmp_path / "missing", project_dir, source_files=(tmp_path / "absent.py",))


def test_training_artifacts_checkout_source_paths(tmp_path):
    import importlib.util

    repo_root = Path(__file__).resolve().parents[2]
    checkout_artifacts_path = repo_root / "python/gobot/rl/training/artifacts.py"
    spec = importlib.util.spec_from_file_location("_checkout_training_artifacts", checkout_artifacts_path)
    assert spec is not None and spec.loader is not None
    checkout_artifacts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checkout_artifacts)

    expected_manual_binding_paths = (
        "src/gobot/python/manual_bindings/manual_binding_app_context.cpp",
        "src/gobot/python/manual_bindings/manual_binding_app_context_batch.cpp",
        "src/gobot/python/manual_bindings/manual_binding_external_simulation.cpp",
        "src/gobot/python/manual_bindings/manual_binding_locomotion_batch.cpp",
    )
    for rel_path in expected_manual_binding_paths:
        assert rel_path in checkout_artifacts._CHECKOUT_SOURCE_PATHS
        assert (repo_root / rel_path).is_file()

    project_dir = tmp_path / "project"
    project_dir.mkdir()
    (project_dir / "world.jscn").write_text('{"__VERSION__": 1}\n')
    out_dir = tmp_path / "checkout_out"
    checkout_artifacts.snapshot_sources(out_dir, project_dir)

    with tarfile.open(out_dir / "sources.tar.gz", "r:gz") as archive:
        names = set(archive.getnames())

    for rel_path in expected_manual_binding_paths:
        assert rel_path in names
    optional_untracked_paths = frozenset({"uv.lock"})
    for rel_path in checkout_artifacts._CHECKOUT_SOURCE_PATHS:
        if rel_path in optional_untracked_paths:
            assert (rel_path in names) == (repo_root / rel_path).is_file()
        else:
            assert (repo_root / rel_path).is_file()
            assert rel_path in names


def test_training_cpu_logger_bookkeeping():
    from gobot.rl.locomotion import logger as loco_logger
    from gobot.rl.training.logging import (
        _install_cpu_logger_bookkeeping,
        install_cpu_logger_bookkeeping,
    )

    assert loco_logger.install_cpu_logger_bookkeeping is install_cpu_logger_bookkeeping
    assert loco_logger._install_cpu_logger_bookkeeping is install_cpu_logger_bookkeeping
    assert _install_cpu_logger_bookkeeping is install_cpu_logger_bookkeeping

    logger = SimpleNamespace(
        device="cuda:0",
        writer=None,
        ep_extras=[],
        cur_reward_sum=torch.zeros(2),
        cur_episode_length=torch.zeros(2),
        cur_ereward_sum=torch.zeros(2),
        cur_ireward_sum=torch.zeros(2),
        rewbuffer=[],
        lenbuffer=[],
        erewbuffer=[],
        irewbuffer=[],
    )
    install_cpu_logger_bookkeeping(logger)
    assert logger.device == "cpu"

    # No-op while writer is None.
    logger.process_env_step(torch.tensor([1.0, 2.0]), torch.tensor([1, 0]), {"episode": {"x": torch.tensor(3.0)}})
    assert logger.rewbuffer == []
    assert logger.ep_extras == []

    logger.writer = object()
    logger.process_env_step(
        torch.tensor([1.5, 2.0]),
        torch.tensor([False, False]),
        {"episode": {"scalar": torch.tensor(4.5), "vec": torch.tensor([1.0, 2.0])}},
        intrinsic_rewards=torch.tensor([0.5, 0.25]),
    )
    assert logger.ep_extras[0]["scalar"] == pytest.approx(4.5)
    assert isinstance(logger.ep_extras[0]["scalar"], float)
    assert logger.ep_extras[0]["vec"].device.type == "cpu"
    assert logger.rewbuffer == []

    logger.process_env_step(
        torch.tensor([0.5, 3.0]),
        torch.tensor([True, False]),
        {"log": {"loss": torch.tensor(0.1)}},
        intrinsic_rewards=torch.tensor([0.5, 0.25]),
    )
    assert logger.rewbuffer == [pytest.approx(3.0)]
    assert logger.lenbuffer == [pytest.approx(2.0)]
    assert logger.erewbuffer == [pytest.approx(2.0)]
    assert logger.irewbuffer == [pytest.approx(1.0)]
    assert float(logger.cur_reward_sum[0]) == 0.0
    assert float(logger.cur_episode_length[0]) == 0.0
    assert float(logger.cur_reward_sum[1]) == pytest.approx(5.5)


def test_training_rsl_rl_update_policy():
    from gobot.rl.locomotion import training as loco_training
    from gobot.rl.training.rsl_rl_loop import update_policy

    assert loco_training.update_policy is update_policy
    assert list(inspect.signature(update_policy).parameters) == [
        "algorithm",
        "environment",
        "observation",
        "steps",
        "record",
        "distributed",
        "timings",
    ]

    events = []
    recorded = []
    timings = {}

    class FakeAlgo:
        def act(self, obs):
            events.append(("act", int(obs["step"].item())))
            return torch.ones(2, 1)

        def process_env_step(self, obs, reward, done, extras):
            events.append(("process", int(obs["step"].item())))

        def compute_returns(self, obs):
            events.append(("compute_returns", int(obs["step"].item())))

        def update(self):
            events.append(("update", None))
            return {"value": 0.25, "surrogate": -0.1}

    step_counter = {"n": 0}

    class FakeEnv:
        device = "cpu"

        def step(self, action):
            step_counter["n"] += 1
            obs = {"step": torch.tensor([float(step_counter["n"])]), "actor": torch.zeros(2, 1)}
            events.append(("step", step_counter["n"]))
            return obs, torch.ones(2), torch.zeros(2, dtype=torch.bool), {"i": step_counter["n"]}

    class FakeDistributed:
        def check_error(self, error, *, phase):
            events.append(("check_error", phase, error))
            if error is not None:
                raise error

    final_obs, losses = update_policy(
        algorithm=FakeAlgo(),
        environment=FakeEnv(),
        observation={"step": torch.tensor([0.0]), "actor": torch.zeros(2, 1)},
        steps=2,
        record=lambda a, r, d, e: recorded.append(e["i"]),
        distributed=FakeDistributed(),
        timings=timings,
    )
    assert int(final_obs["step"].item()) == 2
    assert losses == {"value": 0.25, "surrogate": -0.1}
    assert recorded == [1, 2]
    assert events == [
        ("act", 0),
        ("step", 1),
        ("process", 1),
        ("act", 1),
        ("step", 2),
        ("process", 2),
        ("compute_returns", 2),
        ("check_error", "rollout", None),
        ("update", None),
    ]
    assert timings["collection_s"] >= 0.0 and timings["learning_s"] >= 0.0

    # Rollout error must be synchronized via distributed.check_error before skipping update().
    error_events = []

    class FailingEnv:
        device = "cpu"

        def step(self, action):
            raise RuntimeError("boom")

    class RecordingDistributed:
        def check_error(self, error, *, phase):
            error_events.append((phase, type(error).__name__))
            raise error

    class GuardAlgo(FakeAlgo):
        def update(self):
            pytest.fail("algorithm.update() must not run after rollout error")

    with pytest.raises(RuntimeError, match="boom"):
        update_policy(
            GuardAlgo(),
            FailingEnv(),
            {"step": torch.tensor([0.0])},
            2,
            distributed=RecordingDistributed(),
        )
    assert error_events == [("rollout", "RuntimeError")]


def test_training_stdlib_modules_avoid_heavy_imports():
    import subprocess
    import sys

    code = (
        "import sys; "
        "import gobot.rl.training.status; "
        "import gobot.rl.training.artifacts; "
        "assert 'torch' not in sys.modules, 'torch leaked into stdlib training module'; "
        "assert 'rsl_rl' not in sys.modules, 'rsl_rl leaked into stdlib training module'"
    )
    result = subprocess.run(
        [sys.executable, *(("-S",) if sys.flags.no_site else ()), "-c", code],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_common_distributed_primitives_and_env_parsing(monkeypatch):
    from gobot.rl.locomotion import distributed as loco_dist
    from gobot.rl.supermimic import distributed as sm_dist
    from gobot.rl.tracking import distributed as tracking_dist
    from gobot.rl.training import distributed as training_dist

    # Compatibility re-exports point to canonical implementations.
    assert loco_dist.DistributedTraining is training_dist.DistributedTraining
    assert tracking_dist.DistributedTraining is training_dist.DistributedTraining
    assert loco_dist.cpu_state is common_dist.cpu_state
    assert tracking_dist.cpu_state is common_dist.cpu_state
    assert tracking_dist.state_digest is common_dist.state_digest
    assert sm_dist.GradientReducer is common_dist.GradientReducer

    # Single-process semantics: WORLD_SIZE=1 (or unset) ignores stale or invalid RANK/LOCAL_RANK.
    for world_val in (None, "1"):
        if world_val is None:
            monkeypatch.delenv("WORLD_SIZE", raising=False)
        else:
            monkeypatch.setenv("WORLD_SIZE", world_val)
        monkeypatch.setenv("RANK", "not-an-int")
        monkeypatch.setenv("LOCAL_RANK", "-99")
        assert common_dist.parse_torchrun_env("cpu") == ("cpu", 0, 0, 1)
        assert common_dist.parse_torchrun_env("cuda:0") == ("cuda:0", 0, 0, 1)
        worker = training_dist.DistributedTraining.from_environment("cuda:0")
        assert (worker.device, worker.rank, worker.local_rank, worker.world_size) == ("cuda:0", 0, 0, 1)
        assert worker.algorithm_config is None

    # Multi-process env mapping and validation.
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert common_dist.parse_torchrun_env("cuda:0") == ("cuda:1", 2, 1, 4)
    assert common_dist.parse_torchrun_env("cpu") == ("cpu", 2, 1, 4)

    for env_override in (
        {"WORLD_SIZE": "0", "RANK": "0", "LOCAL_RANK": "0"},
        {"WORLD_SIZE": "2", "RANK": "2", "LOCAL_RANK": "0"},
        {"WORLD_SIZE": "2", "RANK": "-1", "LOCAL_RANK": "0"},
        {"WORLD_SIZE": "2", "RANK": "0", "LOCAL_RANK": "-1"},
    ):
        for k, v in env_override.items():
            monkeypatch.setenv(k, v)
        with pytest.raises(ValueError, match="invalid torchrun rank or world size"):
            common_dist.parse_torchrun_env("cpu")

    # cpu_state clones tensors independently and preserves container types.
    src_tensor = torch.tensor([1.0, 2.0], requires_grad=True)
    nested = {"t": src_tensor, "list": [src_tensor], "tuple": (src_tensor, 7), "raw": "ok"}
    cloned = common_dist.cpu_state(nested)
    assert isinstance(cloned["list"], list) and isinstance(cloned["tuple"], tuple)
    assert cloned["raw"] == "ok" and cloned["tuple"][1] == 7
    assert not cloned["t"].requires_grad
    with torch.no_grad():
        src_tensor.add_(5.0)
    torch.testing.assert_close(cloned["t"], torch.tensor([1.0, 2.0]))

    # state_digest is deterministic across dict key insertion order and sensitive to value/dtype/shape.
    a = {"b": [torch.tensor([1.0, 2.0])], "a": (3, "x")}
    b = {"a": (3, "x"), "b": [torch.tensor([1.0, 2.0])]}
    c = {"a": (3, "x"), "b": [torch.tensor([1.0, 2.0], dtype=torch.float64)]}
    d = {"a": (3, "x"), "b": [torch.tensor([[1.0, 2.0]])]}
    assert common_dist.state_digest(a) == common_dist.state_digest(b)
    assert common_dist.state_digest(a) != common_dist.state_digest(c)
    assert common_dist.state_digest(a) != common_dist.state_digest(d)


def test_distributed_process_group_lifecycles_and_error_semantics(monkeypatch):
    import torch.distributed as dist

    from gobot.rl.supermimic.distributed import Distributed as SuperMimicDistributed
    from gobot.rl.training.distributed import DistributedTraining

    # 1. Single-process DistributedTraining ignores already-initialized PG and never destroys it.
    destroy_calls = []
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "destroy_process_group", lambda: destroy_calls.append("destroy"))
    single = DistributedTraining("cpu", rank=0, local_rank=0, world_size=1)
    single.initialize()
    assert single._owns_group is False
    single.close()
    assert destroy_calls == []

    # 2. Multi-process DistributedTraining rejects an already-initialized PG.
    multi_existing = DistributedTraining("cpu", rank=0, local_rank=0, world_size=2)
    with pytest.raises(RuntimeError, match="PPO training must own its process group"):
        multi_existing.initialize()

    # 3. Multi-process DistributedTraining uses 10-min timeout and double close() destroys once.
    pg_state = {"initialized": False, "init_kwargs": None, "destroys": 0}

    def fake_ppo_init(**kwargs):
        pg_state["initialized"] = True
        pg_state["init_kwargs"] = kwargs

    def fake_destroy():
        pg_state["initialized"] = False
        pg_state["destroys"] += 1

    monkeypatch.setattr(dist, "is_initialized", lambda: pg_state["initialized"])
    monkeypatch.setattr(dist, "init_process_group", fake_ppo_init)
    monkeypatch.setattr(dist, "destroy_process_group", fake_destroy)

    multi = DistributedTraining("cpu", rank=1, local_rank=1, world_size=2)
    multi.initialize()
    assert multi._owns_group is True
    assert pg_state["init_kwargs"] == {
        "backend": "gloo",
        "rank": 1,
        "world_size": 2,
        "timeout": timedelta(minutes=10),
    }
    multi.close()
    multi.close()
    assert multi._owns_group is False
    assert pg_state["destroys"] == 1

    # 4. SuperMimic reuses an external PG even when WORLD_SIZE is unset and close() preserves it.
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    sm_init_calls = []
    sm_destroy_calls = []
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(dist, "get_rank", lambda: 2)
    monkeypatch.setattr(dist, "init_process_group", lambda *a, **kw: sm_init_calls.append((a, kw)))
    monkeypatch.setattr(dist, "destroy_process_group", lambda: sm_destroy_calls.append("destroy"))

    reused = SuperMimicDistributed.initialize("cpu")
    assert reused.world_size == 4
    assert reused.rank == 2
    assert reused.primary is False
    assert reused.owns_group is False
    assert sm_init_calls == []
    reused.close()
    assert sm_destroy_calls == []

    # 5. SuperMimic self-created PG uses 30-min timeout and double close() destroys once.
    sm_pg = {"initialized": False, "init_args": None, "destroys": 0}

    def fake_sm_init(*args, **kwargs):
        sm_pg["initialized"] = True
        sm_pg["init_args"] = (args, kwargs)

    def fake_sm_destroy():
        sm_pg["initialized"] = False
        sm_pg["destroys"] += 1

    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(dist, "is_initialized", lambda: sm_pg["initialized"])
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "init_process_group", fake_sm_init)
    monkeypatch.setattr(dist, "destroy_process_group", fake_sm_destroy)

    owned = SuperMimicDistributed.initialize("cpu")
    assert owned.owns_group is True
    assert owned.world_size == 2 and owned.rank == 0 and owned.primary is True
    assert sm_pg["init_args"] == (("gloo",), {"timeout": timedelta(minutes=30)})
    owned.close()
    owned.close()
    assert owned.owns_group is False
    assert sm_pg["destroys"] == 1

    # 6. Error propagation semantics: on_main preserves original exception on rank 0 vs primary_call wraps in RuntimeError.
    def fake_broadcast_object_list(obj_list, src=0, device=None):
        del src, device
        return obj_list

    monkeypatch.setattr(dist, "broadcast_object_list", fake_broadcast_object_list)
    ppo_rank0 = DistributedTraining("cpu", rank=0, local_rank=0, world_size=2)
    with pytest.raises(ValueError, match="original value error"):
        ppo_rank0.on_main(lambda: (_ for _ in ()).throw(ValueError("original value error")))

    def fake_peer_broadcast(obj_list, src=0, device=None):
        del src, device
        obj_list[0] = None
        obj_list[1] = "ValueError: original value error"

    monkeypatch.setattr(dist, "broadcast_object_list", fake_peer_broadcast)
    ppo_rank1 = DistributedTraining("cpu", rank=1, local_rank=1, world_size=2)
    with pytest.raises(RuntimeError, match="rank 0 failed: ValueError: original value error"):
        ppo_rank1.on_main(lambda: "unused")

    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    sm_single = SuperMimicDistributed("cpu")
    with pytest.raises(RuntimeError, match="OSError: disk full"):
        sm_single.primary_call(lambda: (_ for _ in ()).throw(OSError("disk full")))


def test_gradient_reducer_bucketing_layout_and_step_order(monkeypatch):
    import torch.distributed as dist

    from gobot.rl.supermimic.optim import _optimize_step

    # 1. Safe no-op when process group is uninitialized or world_size == 1.
    def fail_collective(*args, **kwargs):
        raise AssertionError("collectives must not run in single-process mode")

    monkeypatch.setattr(dist, "all_gather_object", fail_collective)
    monkeypatch.setattr(dist, "all_reduce", fail_collective)
    p_single = torch.nn.Parameter(torch.ones(3))
    p_single.grad = torch.tensor([2.0, 4.0, 6.0])

    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    common_dist.GradientReducer()([p_single])
    torch.testing.assert_close(p_single.grad, torch.tensor([2.0, 4.0, 6.0]))

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 1)
    common_dist.GradientReducer()([p_single])
    torch.testing.assert_close(p_single.grad, torch.tensor([2.0, 4.0, 6.0]))

    # 2. Mixed-dtype bucketing order, in-place writeback, and grad=None preservation.
    p_f32_a = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))
    p_none = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
    p_f64_a = torch.nn.Parameter(torch.zeros(3, dtype=torch.float64))
    p_f32_b = torch.nn.Parameter(torch.zeros((2, 2), dtype=torch.float32))
    p_f64_b = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))

    p_f32_a.grad = torch.tensor([1.0, 3.0], dtype=torch.float32)
    p_none.grad = None
    p_f64_a.grad = torch.tensor([2.0, 4.0, 6.0], dtype=torch.float64)
    p_f32_b.grad = torch.tensor([[5.0, 7.0], [9.0, 11.0]], dtype=torch.float32)
    p_f64_b.grad = torch.tensor([8.0], dtype=torch.float64)
    params = [p_f32_a, p_none, p_f64_a, p_f32_b, p_f64_b]
    grad_ids = {i: id(p.grad) for i, p in enumerate(params) if p.grad is not None}

    bucket_calls = []

    def fake_all_gather_same(out, obj):
        for i in range(len(out)):
            out[i] = obj

    def fake_all_reduce_add_peer(flat):
        bucket_calls.append((flat.dtype, flat.numel()))
        # Simulate rank 0 + rank 1 where rank 1 has (rank0_grad + 2.0).
        flat.mul_(2.0).add_(2.0)

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "all_gather_object", fake_all_gather_same)
    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce_add_peer)

    reducer = common_dist.GradientReducer()
    reducer(params)

    assert bucket_calls == [(torch.float32, 6), (torch.float64, 4)]
    assert p_none.grad is None
    for i, p in enumerate(params):
        if i in grad_ids:
            assert id(p.grad) == grad_ids[i]
    torch.testing.assert_close(p_f32_a.grad, torch.tensor([2.0, 4.0], dtype=torch.float32))
    torch.testing.assert_close(p_f64_a.grad, torch.tensor([3.0, 5.0, 7.0], dtype=torch.float64))
    torch.testing.assert_close(
        p_f32_b.grad, torch.tensor([[6.0, 8.0], [10.0, 12.0]], dtype=torch.float32)
    )
    torch.testing.assert_close(p_f64_b.grad, torch.tensor([9.0], dtype=torch.float64))

    # 3. Post-warmup layout change must raise RuntimeError.
    p_none.grad = torch.ones(4, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="official learner gradient layout changed after warmup"):
        reducer(params)

    # 4. First-step cross-rank layout mismatch must raise RuntimeError.
    def fake_all_gather_mismatch(out, obj):
        out[0] = obj
        out[1] = tuple((shape, dtype, not has_grad) for shape, dtype, has_grad in obj)

    monkeypatch.setattr(dist, "all_gather_object", fake_all_gather_mismatch)
    with pytest.raises(RuntimeError, match="gradient layout differs across official learner ranks"):
        common_dist.GradientReducer()([p_f32_a])

    # 5. SuperMimic _optimize_step enforces reduce -> clip -> optimizer.step ordering.
    order = []
    param = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    loss = (param * param).sum()

    class RecordingOptimizer:
        def zero_grad(self, set_to_none=True):
            order.append("zero_grad")
            param.grad = None

        def step(self):
            order.append("step")

    real_clip = torch.nn.utils.clip_grad_norm_

    def recording_clip(parameters, max_norm):
        order.append("clip")
        return real_clip(parameters, max_norm=max_norm)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", recording_clip)
    _optimize_step(
        [RecordingOptimizer()],
        loss,
        [param],
        max_norm=1.0,
        reduce_grads=lambda ps: order.append("reduce"),
    )
    assert order == ["zero_grad", "reduce", "clip", "step"]


def test_rl_common_torch_free_submodules_import_without_torch():
    source = """
import sys
sys.modules["torch"] = None
import gobot.rl.common as common
from gobot.rl.common import io, motion_io, scene_utils
assert hasattr(io, "atomic_json")
assert hasattr(motion_io, "sha256_file")
assert hasattr(scene_utils, "find_node_by_name")
assert set(common.__all__) <= set(dir(common))
"""
    result = subprocess.run(
        [sys.executable, *(("-S",) if sys.flags.no_site else ()), "-c", source],
        cwd=Path(__file__).resolve().parents[2],
        env=os.environ.copy(),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
