"""Snapshot, contact, replay and load-transfer contracts for the VBD provider."""
from copy import deepcopy
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import gobot
from gobot.sim.providers.newton_vbd import NewtonVBDConfig, NewtonVBDProvider
from gobot.sim.providers._newton_vbd_model import interacts


EXAMPLE = Path(__file__).resolve().parents[2] / 'examples/conveyor_packages'


@pytest.fixture
def legacy_conveyor_snapshot(tmp_path, monkeypatch):
    """Keep the existing drop/belt regressions in their authored LEAP workcell."""
    monkeypatch.syspath_prepend(str(EXAMPLE))
    from build_scene import build_scene
    from conveyor_newton_runtime import prepare_snapshot
    build_scene(tmp_path, hand_model='leap')
    context = gobot.app.create_context()
    try:
        context.set_project_path(str(tmp_path))
        context.load_scene('res://conveyor_packages.jscn')
        return prepare_snapshot(context.compile_physics_scene_snapshot())
    finally:
        context.clear_scene()


def test_engine_snapshot_owns_geometry_and_preserves_authored_transforms(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    from conveyor_sharpa import ROBOT_NAMES, TABLE_LEFT, TABLE_TOP, BELT_CENTER
    context = gobot.app.create_context()
    try:
        context.set_project_path(str(EXAMPLE))
        root = context.load_scene('res://conveyor_packages.jscn')
        snapshot = context.compile_physics_scene_snapshot()
        assert not context.has_world
        assert snapshot['schema_version'] == 1
        assert len(snapshot['deformables']) == 4
        hand_shapes = 0
        for robot in snapshot['robots']:
            if robot['name'] not in ROBOT_NAMES:
                continue
            for link in robot['links']:
                for shape in link['shapes']:
                    # Retain the grasp pads while allowing the housing to slide.
                    expected = 2. if 'elastomer' in shape['name'] else .6
                    assert shape['material']['friction'] == pytest.approx(expected)
                    hand_shapes += 1
        assert hand_shapes > 0
        table = snapshot['robots'][0]['links'][0]
        assert table['mass'] == 300.
        np.testing.assert_allclose(table['shapes'][1]['transform']['matrix'][:3, 3], [(1.30+TABLE_LEFT)/2, BELT_CENTER[1], TABLE_TOP-.04])
        before = deepcopy(snapshot['deformables'][0]['vertices'])
        snapshot['deformables'][0]['vertices'][0] = [99., 99., 99.]
        fresh = context.compile_physics_scene_snapshot()
        np.testing.assert_equal(fresh['deformables'][0]['vertices'], before)
        root.position = (2., 3., 4.)
        moved = context.compile_physics_scene_snapshot()
        np.testing.assert_allclose(moved['robots'][0]['links'][0]['global_transform']['matrix'][:3, 3], [2., 3., 4.])
        context.clear_scene()
        assert len(fresh['deformables'][0]['vertices']) > 0
    finally:
        context.clear_scene()


def test_config_and_collision_filter_contract():
    for values in ({'substeps': 0}, {'iterations': True}, {'particle_radius': float('nan')},
                   {'fixed_time_step': -.1}, {'soft_friction': -1.},
                   {'soft_contact_stiffness': 0.}, {'soft_contact_stiffness': True},
                   {'soft_contact_damping': -1.}, {'rigid_soft_contact_damping': -1.},
                   {'rigid_soft_contact_damping': True},
                   {'rigid_soft_contact_stiffness': 0.}, {'rigid_soft_contact_stiffness': -10.},
                   {'rigid_soft_contact_stiffness': float('nan')},
                   {'rigid_soft_contact_stiffness': float('inf')},
                   {'rigid_soft_contact_stiffness': True},
                   {'deterministic': 'invalid'}, {'deterministic': True}, {'deterministic': 1},
                   {'deterministic': 'run_to_run', 'self_contact': True, 'capture_graph': True},
                   {'deterministic': 'gpu_to_gpu', 'self_contact': True, 'capture_graph': True},
                   {'membrane_strain_relaxation_time': -0.01},
                   {'membrane_strain_relaxation_time': float('nan')},
                   {'membrane_strain_relaxation_time': True},
                   {'bending_relaxation_time': -0.01},
                   {'bending_relaxation_time': float('inf')},
                   {'bending_relaxation_time': True},
                   {'joint_linear_damping': -1.}):
        with pytest.raises(ValueError):
            NewtonVBDConfig(**values)
    # Valid deterministic combinations (non-graphed, non-self-contact, or contacts-only with graph).
    assert NewtonVBDConfig(deterministic='contacts', self_contact=True, capture_graph=True).deterministic == 'contacts'
    assert NewtonVBDConfig(deterministic='run_to_run', self_contact=True, capture_graph=False).deterministic == 'run_to_run'
    assert NewtonVBDConfig(deterministic='gpu_to_gpu', self_contact=False, capture_graph=True).deterministic == 'gpu_to_gpu'
    # Legacy positional arguments up through rigid_soft_dat must retain exact field binding.
    positional = NewtonVBDConfig(
        'cpu', .004, 6, 12, .0015, .003, 1.5e5, 20., 800., .2, 1.5, .01, .75, .88,
        5.e4, 10., 1., 1024, 2048, 512, False, False, True,
    )
    assert positional.device == 'cpu'
    assert positional.fixed_time_step == pytest.approx(.004)
    assert positional.substeps == 6
    assert positional.iterations == 12
    assert positional.rigid_soft_contact_damping == pytest.approx(1.5)
    assert positional.strain_relaxation_time == pytest.approx(.01)
    assert positional.self_contact is False
    assert positional.capture_graph is False
    assert positional.rigid_soft_dat is True
    assert positional.rigid_soft_contact_stiffness is None
    assert positional.deterministic == 'none'
    assert positional.membrane_strain_relaxation_time is None
    assert positional.bending_relaxation_time is None
    assert NewtonVBDConfig(rigid_soft_contact_stiffness=2500.).rigid_soft_contact_stiffness == pytest.approx(2500.)
    split_cfg = NewtonVBDConfig(strain_relaxation_time=.002, membrane_strain_relaxation_time=0., bending_relaxation_time=.04)
    assert split_cfg.membrane_strain_relaxation_time == 0.0
    assert split_cfg.bending_relaxation_time == pytest.approx(.04)
    assert interacts(dict(collision_layer=1, collision_mask=2), dict(collision_layer=2, collision_mask=0))
    assert not interacts(dict(collision_layer=1, collision_mask=0), dict(collision_layer=2, collision_mask=0))
    # Dependency-free check: finalize_self_contact_filters must never silently skip missing detectors.
    from types import SimpleNamespace
    from gobot.sim.providers._newton_vbd_model import ModelCompiler
    stub = SimpleNamespace(model=SimpleNamespace(tri_count=2, edge_count=4))
    with pytest.raises(RuntimeError, match='collision detector'):
        ModelCompiler.finalize_self_contact_filters(stub, None)
    with pytest.raises(RuntimeError, match='edge_filtering_list'):
        ModelCompiler.finalize_self_contact_filters(
            stub, SimpleNamespace(edge_filtering_list=None, edge_filtering_list_offsets=None)
        )


def test_scoped_deterministic_thread_isolation_and_module_options():
    """Concurrent determinism scopes must not interleave, leak globals, or lock captured graphs."""
    import threading
    from types import SimpleNamespace
    from gobot.sim.providers.newton_vbd import _WARP_DETERMINISTIC_LOCK

    def _lock_free_from_other_thread() -> bool:
        result = []

        def probe():
            acquired = _WARP_DETERMINISTIC_LOCK.acquire(blocking=False)
            if acquired:
                _WARP_DETERMINISTIC_LOCK.release()
            result.append(acquired)

        t = threading.Thread(target=probe)
        t.start()
        t.join(timeout=5.0)
        assert not t.is_alive()
        return result[0]

    def _make_stub(fake_wp, mode):
        stub = NewtonVBDProvider.__new__(NewtonVBDProvider)
        stub.wp = fake_wp
        stub._solver_deterministic = mode
        return stub

    # 1. Two-thread controlled interleaving (exact cross-thread contamination scenario):
    #    Thread A holds mode=1 while Thread B attempts to enter mode=0 (and mode=2 in a second pass).
    #    Thread B must block until Thread A exits, Thread A must never see Thread B's mode, and
    #    global (deterministic, deterministic_max_records) must be restored cleanly after both exit.
    for initial_mode, initial_records, mode_a, mode_b in (
        (0, 13, 1, 0),
        (0, 17, 1, 2),
        (2, 9, 0, 1),
    ):
        fake_wp = SimpleNamespace(
            config=SimpleNamespace(deterministic=initial_mode, deterministic_max_records=initial_records)
        )
        prov_a = _make_stub(fake_wp, mode_a)
        prov_b = _make_stub(fake_wp, mode_b)
        a_entered = threading.Event()
        release_a = threading.Event()
        b_attempting = threading.Event()
        b_entered = threading.Event()
        observed = {}
        errors = []

        def run_a():
            try:
                with prov_a._scoped_deterministic():
                    observed['a_start'] = (fake_wp.config.deterministic, fake_wp.config.deterministic_max_records)
                    a_entered.set()
                    assert release_a.wait(timeout=5.0)
                    observed['a_end'] = (fake_wp.config.deterministic, fake_wp.config.deterministic_max_records)
            except BaseException as exc:  # pragma: no cover - surfaced below
                errors.append(exc)

        def run_b():
            try:
                b_attempting.set()
                with prov_b._scoped_deterministic():
                    observed['b'] = (fake_wp.config.deterministic, fake_wp.config.deterministic_max_records)
                    b_entered.set()
            except BaseException as exc:  # pragma: no cover - surfaced below
                errors.append(exc)

        ta = threading.Thread(target=run_a)
        tb = threading.Thread(target=run_b)
        ta.start()
        assert a_entered.wait(timeout=5.0)
        tb.start()
        assert b_attempting.wait(timeout=5.0)
        # Thread B must remain blocked while Thread A holds the determinism scope.
        assert not b_entered.wait(timeout=0.08)
        release_a.set()
        ta.join(timeout=5.0)
        tb.join(timeout=5.0)
        assert not ta.is_alive() and not tb.is_alive()
        assert not errors, errors
        assert observed['a_start'] == (mode_a, 0)
        assert observed['a_end'] == (mode_a, 0)
        assert observed['b'] == (mode_b, 0)
        assert fake_wp.config.deterministic == initial_mode
        assert fake_wp.config.deterministic_max_records == initial_records

    # 2. Same-thread reentrant nesting and exception-exit restoration.
    fake_wp = SimpleNamespace(config=SimpleNamespace(deterministic=0, deterministic_max_records=11))
    outer = _make_stub(fake_wp, 1)
    inner = _make_stub(fake_wp, 2)
    with pytest.raises(RuntimeError, match='outer'):
        with outer._scoped_deterministic():
            assert (fake_wp.config.deterministic, fake_wp.config.deterministic_max_records) == (1, 0)
            with pytest.raises(RuntimeError, match='inner'):
                with inner._scoped_deterministic():
                    assert (fake_wp.config.deterministic, fake_wp.config.deterministic_max_records) == (2, 0)
                    raise RuntimeError('inner')
            # Outer scope state must remain intact after inner exception unwind.
            assert (fake_wp.config.deterministic, fake_wp.config.deterministic_max_records) == (1, 0)
            raise RuntimeError('outer')
    assert (fake_wp.config.deterministic, fake_wp.config.deterministic_max_records) == (0, 11)
    assert _lock_free_from_other_thread() is True

    # 3. _simulate() and reset() must hold _WARP_DETERMINISTIC_LOCK across _apply_module_options().
    class _Zeroable:
        def zero_(self):
            pass

        def fill_(self, _v):
            pass

    for entry_point in ('_simulate', 'reset'):
        fake_wp = SimpleNamespace(
            config=SimpleNamespace(deterministic=0, deterministic_max_records=5),
            copy=lambda *_a, **_kw: None,
        )
        lock_observed = []

        class _ProbeSolver:
            particle_enable_self_contact = False

            def _apply_module_options(self):
                lock_observed.append((
                    _lock_free_from_other_thread(),
                    fake_wp.config.deterministic,
                    fake_wp.config.deterministic_max_records,
                ))
                if entry_point == '_simulate':
                    raise RuntimeError('stop_after_apply')

            def reset(self, _state):
                pass

        stub = _make_stub(fake_wp, 1)
        stub.closed = False
        stub.solver = _ProbeSolver()
        stub.kernels = SimpleNamespace()
        stub.model = SimpleNamespace(body_count=0, particle_count=0, tri_count=0, device='cpu')
        stub.contacts = SimpleNamespace(soft_contact_count=_Zeroable(), rigid_contact_count=_Zeroable())
        stub.pipeline = SimpleNamespace()
        stub.compiler = SimpleNamespace(joints={})
        stub.control = SimpleNamespace(joint_target_q=None)
        stub._targets = np.empty(0, dtype=np.float32)
        stub._initial_states = (object(), object())
        stub.state, stub.next_state = stub._initial_states
        for attr in ('limited_targets', 'nodal_force', 'soft_drive', 'particle_external', 'body_external',
                     'body_drive', 'surface_velocity', 'surface_active', 'contact_force', 'contact_position',
                     'peak_contact_counts', 'peak_self_contact_counts', 'self_contact_overflow',
                     'minimum_tet_volume', 'maximum_soft_penetration'):
            setattr(stub, attr, _Zeroable())
        if entry_point == '_simulate':
            with pytest.raises(RuntimeError, match='stop_after_apply'):
                stub._simulate(0.0005)
        else:
            stub.reset()
        assert lock_observed == [(False, 1, 0)]
        assert (fake_wp.config.deterministic, fake_wp.config.deterministic_max_records) == (0, 5)
        assert _lock_free_from_other_thread() is True

    # 4. Already-captured CUDA graph replay hot path must NOT acquire _WARP_DETERMINISTIC_LOCK.
    lock_held = threading.Event()
    release_lock = threading.Event()

    def hold_lock():
        with _WARP_DETERMINISTIC_LOCK:
            lock_held.set()
            assert release_lock.wait(timeout=5.0)

    holder = threading.Thread(target=hold_lock)
    holder.start()
    assert lock_held.wait(timeout=5.0)
    try:
        launched = []
        g0, g1 = object(), object()
        s0, s1 = object(), object()
        graph_stub = _make_stub(
            SimpleNamespace(capture_launch=lambda graph: launched.append(graph)),
            0,
        )
        graph_stub.closed = False
        graph_stub.fixed_time_step = 0.002
        graph_stub.session_substeps = 4
        graph_stub.microsteps = 0
        graph_stub.tick = 0
        graph_stub.graphs = [g0, g1]
        graph_stub.graph_states = [(s1, s0), (s0, s1)]
        res = graph_stub.advance_microstep(0.0005)
        assert len(res) == 1 and res[0].completed is True
        assert launched == [g0]
        assert (graph_stub.state, graph_stub.next_state) == (s1, s0)
    finally:
        release_lock.set()
        holder.join(timeout=5.0)
        assert not holder.is_alive()


def test_authored_mailer_seams_clear_self_contact_margin(monkeypatch):
    """A closed film must not start with its opposite sheet in self-contact."""
    monkeypatch.syspath_prepend(str(EXAMPLE))
    from conveyor_newton_runtime import default_config
    context = gobot.app.create_context()
    try:
        context.set_project_path(str(EXAMPLE))
        context.load_scene('res://conveyor_packages.jscn')
        snapshot = context.compile_physics_scene_snapshot()
    finally:
        context.clear_scene()
    margin = 2 * default_config().particle_radius
    for body in snapshot['deformables']:
        if body['model'] != 1:
            continue
        bottom, top = np.split(np.asarray(body['vertices']), 2)
        np.testing.assert_array_equal(bottom[:, :2], top[:, :2])
        assert (top[:, 2] - bottom[:, 2]).min() > margin, body['name']
        if body['name'] == 'soft_mailer_blue':
            # A fingertip extending 15 mm into the front edge must span at
            # least three rows; the coarse edge could balance on one vertex.
            centerline = bottom[np.abs(bottom[:, 0]) < 1.e-7, 1]
            assert np.count_nonzero(centerline - centerline.min() < .015) >= 3


def _small_snapshot():
    from libuipc_test_scenes import _soft_box, _kinematic_box
    context = gobot.app.create_context()
    root = gobot.create_node('Node3D', 'VBDRegression')
    ground = gobot.create_node('Robot3D', 'ground')
    root.add_child(ground)
    _kinematic_box(ground, 'support', (1., 1., .1), (0., 0., -.05))
    root.add_child(_soft_box('soft', (.08, .08, .06), (0., 0., .07)))
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'world.jscn'
        gobot.save_scene(root, str(path))
        context.set_project_path(directory)
        context.load_scene('res://world.jscn')
        snapshot = context.compile_physics_scene_snapshot()
    context.clear_scene()
    return snapshot


def test_bending_hinge_vertices_do_not_share_a_parallel_solver_color():
    import newton
    import warp as wp
    from gobot.sim.providers._newton_vbd_model import ModelCompiler
    snapshot = _small_snapshot()
    snapshot['robots'] = []
    film = snapshot['deformables'][0]
    film.update(model=1, vertices=[[0., 0., 0.], [.1, 0., 0.],
                                  [0., .1, 0.], [.1, .1, .01]],
                triangles=[0, 1, 2, 2, 1, 3], tetrahedra=[],
                thickness=.00012, bending_stiffness=.001)
    model = ModelCompiler(snapshot, NewtonVBDConfig(device='cpu'), newton, wp).compile()
    colors = model.particle_colors.numpy()
    hinges = model.edge_indices.numpy()
    interior = hinges[np.all(hinges >= 0, axis=1)]
    assert len(interior) == 1
    # The opposite corners share no triangle, but both change the same bend.
    # Three-color triangle coloring must not run those two updates together.
    assert len(np.unique(colors[interior[0]])) == 4


def test_folded_film_internal_contacts_have_equal_and_opposite_reactions():
    """A topological exclusion must not leave only one side of an edge pair."""
    import newton
    import warp as wp
    from gobot.sim.providers._newton_vbd_model import ModelCompiler
    from newton._src.solvers.vbd.particle_vbd_kernels import (
        accumulate_self_contact_force_and_hessian,
    )

    snapshot = _small_snapshot()
    snapshot['robots'] = []
    nx, ny = 7, 5
    vertices = [[.005*x, .005*y, 0.] for y in range(ny) for x in range(nx)]
    triangles = []
    for y in range(ny - 1):
        for x in range(nx - 1):
            a = y*nx + x
            triangles.extend((a, a+1, a+nx, a+1, a+nx+1, a+nx))
    snapshot['deformables'][0].update(
        model=1, vertices=vertices, triangles=triangles, tetrahedra=[],
        thickness=.00012, bending_stiffness=.001, self_collision_enabled=True)
    compiler = ModelCompiler(snapshot, NewtonVBDConfig(device='cpu'), newton, wp)
    model = compiler.compile()
    solver = newton.solvers.SolverVBD(
        model, particle_enable_self_contact=True, particle_self_contact_margin=.002,
        particle_self_contact_gap=.002, rigid_compliant_alm=True)
    compiler.finalize_self_contact_filters(solver.trimesh_collision_detector)
    state = model.state()
    q = state.particle_q.numpy()
    angle = (np.arange(len(q)) % nx) / (nx - 1) * 1.85*np.pi
    q[:, 0] = .002*np.cos(angle)
    q[:, 2] = .02 + .002*np.sin(angle)
    q += np.random.default_rng(5).normal(0., .0003, q.shape).astype(np.float32)
    state.particle_q.assign(q)
    solver.particle_q_prev.assign(q)
    solver._collision_detection_penetration_free(state)

    info = solver.trimesh_collision_detector.collision_info
    data = info.edge_colliding_edges.numpy().reshape(-1, 2)
    pairs = set()
    for offset, count, capacity in zip(info.edge_colliding_edges_offsets.numpy()[:-1],
                                      info.edge_colliding_edges_count.numpy(),
                                      info.edge_colliding_edges_buffer_sizes.numpy(), strict=True):
        assert count <= capacity
        pairs.update(map(tuple, data[offset:offset+count]))
    assert pairs
    assert all((b, a) in pairs for a, b in pairs)

    # Evaluate at one common pose, without gravity, supports or external force.
    # The sum must vanish even though individual contacts are under load. This
    # fixture produced a spurious 3.7 N resultant with the asymmetric filter.
    solver.particle_forces.zero_()
    solver.particle_hessians.zero_()
    for color in range(len(model.particle_color_groups)):
        wp.launch(accumulate_self_contact_force_and_hessian,
                  solver.particle_self_contact_evaluation_kernel_launch_size,
                  [.00025, color, solver.particle_q_prev, state.particle_q,
                   model.particle_colors, model.tri_indices, model.edge_indices,
                   solver.trimesh_collision_info, solver.particle_self_contact_margin,
                   model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu,
                   solver.friction_epsilon, solver._self_contact_edge_edge_parallel_epsilon],
                  [solver.particle_forces, solver.particle_hessians], device=model.device)
    forces = solver.particle_forces.numpy()
    assert np.linalg.norm(forces, axis=1).sum() > 1.
    np.testing.assert_allclose(forces.sum(axis=0), 0., atol=1.e-4)


def test_finalize_self_contact_filters_rejects_missing_detector_or_edge_list():
    from types import SimpleNamespace
    import newton
    import warp as wp
    from gobot.sim.providers._newton_vbd_model import ModelCompiler

    snapshot = _small_snapshot()
    snapshot['robots'] = []
    snapshot['deformables'][0].update(
        model=1,
        vertices=[[0., 0., 0.], [.1, 0., 0.], [0., .1, 0.], [.1, .1, .01]],
        triangles=[0, 1, 2, 2, 1, 3],
        tetrahedra=[],
        thickness=.00012,
        bending_stiffness=.001,
    )
    compiler = ModelCompiler(snapshot, NewtonVBDConfig(device='cpu'), newton, wp)
    compiler.compile()
    assert compiler.model.edge_count > 0
    with pytest.raises(RuntimeError, match='collision detector'):
        compiler.finalize_self_contact_filters(None)
    with pytest.raises(RuntimeError, match='edge_filtering_list'):
        compiler.finalize_self_contact_filters(SimpleNamespace(edge_filtering_list=None, edge_filtering_list_offsets=None))


@pytest.mark.skipif(os.environ.get('GOBOT_RUN_NEWTON_GPU_TEST') != '1', reason='explicit CUDA opt-in')
def test_cuda_mesh_contact_builds_sdf_and_supports_a_soft_body():
    import trimesh
    snapshot = _small_snapshot()
    shape = snapshot['robots'][0]['links'][0]['shapes'][0]
    box = trimesh.creation.box(extents=shape['size'])
    shape.update(type=5, vertices=box.vertices.tolist(), indices=box.faces.flatten().tolist())
    provider = NewtonVBDProvider(snapshot, config=NewtonVBDConfig(
        substeps=8, rigid_soft_contact_damping=2., strain_relaxation_time=.02,
        rigid_contact_capacity=128, soft_contact_capacity=4096, body_particle_contact_capacity=4096))
    try:
        assert len(provider.compiler.meshes) == 1
        assert next(iter(provider.compiler.meshes.values())).sdf is not None
        provider.step(nsteps=300)
        q = provider.state.particle_q.numpy()
        assert np.isfinite(q).all()
        assert -.001 < q[:, 2].min() < .005
        assert np.sqrt(np.mean(provider.state.particle_qd.numpy()**2)) < .02
        assert provider.read_state()['minimum_tet_volume_ratio'] > .5
    finally:
        provider.close()


@pytest.mark.skipif(os.environ.get('GOBOT_RUN_NEWTON_GPU_TEST') != '1', reason='explicit CUDA opt-in')
def test_cuda_belt_contact_transports_and_stops_without_lifting_the_soft_body():
    provider = NewtonVBDProvider(_small_snapshot(), config=NewtonVBDConfig(
        substeps=8, rigid_soft_contact_damping=2., strain_relaxation_time=.02,
        rigid_contact_capacity=128, soft_contact_capacity=4096, body_particle_contact_capacity=4096))
    try:
        provider.set_surface_velocity('ground', 'support', (0., 0., 0.))
        provider.step(nsteps=200)
        initial = provider.state.particle_q.numpy().mean(0)
        centers, vertical_speed = [], []
        provider.set_surface_velocity('ground', 'support', (.2, 0., 0.))
        for _ in range(30):
            provider.step(nsteps=10)
            centers.append(provider.state.particle_q.numpy().mean(0))
            vertical_speed.append(np.sqrt(np.mean(provider.state.particle_qd.numpy()[:, 2]**2)))
        centers = np.array(centers)
        assert centers[-1, 0] - initial[0] > .06
        assert np.max(np.abs(centers[:, 2] - initial[2])) < .003
        assert max(vertical_speed) < .03
        # Stopped surfaces retain contact friction, with no old servo force
        # left over from the preceding moving-belt time step.
        provider.set_surface_velocity('ground', 'support', (0., 0., 0.))
        provider.step(nsteps=300)
        velocity = provider.state.particle_qd.numpy()
        assert np.sqrt(np.mean(np.sum(velocity**2, axis=1))) < .01
        assert provider.read_state()['minimum_tet_volume_ratio'] > .5
    finally:
        provider.close()


@pytest.mark.skipif(os.environ.get('GOBOT_RUN_NEWTON_GPU_TEST') != '1', reason='explicit CUDA opt-in')
def test_cuda_filled_mailer_rides_a_flat_belt_without_local_jumps(monkeypatch, legacy_conveyor_snapshot):
    """Exercise the closed film plus fill, not only a solid soft test block."""
    from dataclasses import replace
    monkeypatch.syspath_prepend(str(EXAMPLE))
    from conveyor_newton_runtime import default_config
    snapshot = legacy_conveyor_snapshot
    snapshot['robots'] = [r for r in snapshot['robots'] if r['name'] in ('warehouse_frame', 'conveyor')]
    snapshot['deformables'] = [b for b in snapshot['deformables'] if b['name'].startswith('soft_mailer_blue')]
    for body in snapshot['deformables']:
        for axis, delta in enumerate((-.9, .955, 0.)):
            body['transform']['matrix'][axis][3] += delta
            body['transform']['position'][axis] += delta
    provider = NewtonVBDProvider(snapshot, config=replace(default_config(),
        rigid_contact_capacity=2048, soft_contact_capacity=32768, body_particle_contact_capacity=16384))
    try:
        provider.set_surface_velocity('conveyor', 'belt_surface', (0., 0., 0.))
        provider.step(nsteps=500)
        mass = provider.model.particle_mass.numpy()
        start = provider.state.particle_q.numpy()
        start_center = np.average(start, axis=0, weights=mass)
        count = len(snapshot['deformables'][0]['vertices'])
        previous = start[:count].copy()
        for i in range(150):
            provider.set_surface_velocity('conveyor', 'belt_surface', (.35 * min(i * .02 / .5, 1.), 0., 0.))
            provider.step(nsteps=10)
            q = provider.state.particle_q.numpy()
            velocity = provider.state.particle_qd.numpy()
            center = np.average(q, axis=0, weights=mass)
            assert abs(center[2] - start_center[2]) < .002
            assert np.max(q[:count, 2] - previous[:, 2]) < .005
            assert np.sqrt(np.mean(velocity[:count, 2]**2)) < .03
            assert q[:count, 2].min() < .565
            previous = q[:count].copy()
        assert center[0] - start_center[0] > .8
        assert provider.read_state()['minimum_tet_volume_ratio'] > .5
    finally:
        provider.close()


@pytest.mark.skipif(os.environ.get('GOBOT_RUN_NEWTON_GPU_TEST') != '1', reason='explicit CUDA opt-in')
def test_cuda_fixed_support_contact_graph_replay_and_reset():
    snapshot = _small_snapshot()
    results = []
    for graph in (False, True):
        config = NewtonVBDConfig(capture_graph=graph, self_contact=False,
                    rigid_contact_capacity=128, soft_contact_capacity=4096, body_particle_contact_capacity=4096)
        provider = NewtonVBDProvider(snapshot, config=config)
        try:
            initial = provider.snapshot_arrays(provider.scene_fields, (0,))
            for _ in range(150):
                provider.step()
            state = provider.read_state()
            np.testing.assert_allclose(state['links']['ground/support'], [0, 0, -.05, 0, 0, 0, 1], atol=1.e-8)
            q = state['deformables']['soft']['positions']
            assert q[:, 2].min() > -.001
            assert q[:, 2].max() < .065
            assert state['soft_contact_count'] > 0
            assert state['max_soft_penetration'] < .001
            assert state['peak_soft_penetration'] >= state['max_soft_penetration'] - 1.e-6
            assert state['deformables']['soft']['contact_forces'][:, 2].sum() > 0
            provider.reset()
            restored = provider.snapshot_arrays(provider.scene_fields, (0,))
            assert provider.read_state()['peak_soft_penetration'] == 0.
            for field in initial:
                np.testing.assert_array_equal(initial[field], restored[field])
            provider.step(nsteps=25)
            first = provider.read_state()['deformables']['soft']['positions']
            provider.advance_microstep(.0005)
            provider.reset()
            provider.step(nsteps=25)
            np.testing.assert_allclose(provider.read_state()['deformables']['soft']['positions'], first, atol=2.e-6)
            results.append(first)
            with pytest.raises(KeyError):
                provider.snapshot_arrays(('unknown',), (0,))
        finally:
            provider.close()
        with pytest.raises(RuntimeError):
            provider.step()
    np.testing.assert_allclose(*results, atol=2.e-6)


@pytest.mark.skipif(os.environ.get('GOBOT_RUN_NEWTON_GPU_TEST') != '1', reason='explicit CUDA opt-in')
def test_cuda_light_film_and_contents_settle_without_energy_growth():
    """Rigid-body contact impedance previously launched the 30 g film/core pair."""
    context = gobot.app.create_context()
    try:
        context.set_project_path(str(EXAMPLE))
        context.load_scene('res://conveyor_packages.jscn')
        snapshot = context.compile_physics_scene_snapshot()
    finally:
        context.clear_scene()
    snapshot['robots'] = [r for r in snapshot['robots'] if r['name'] in ('warehouse_frame', 'conveyor')]
    snapshot['deformables'] = [b for b in snapshot['deformables'] if b['name'].startswith('soft_mailer_blue')]
    provider = NewtonVBDProvider(snapshot, config=NewtonVBDConfig(
        substeps=8, contact_damping=1000., rigid_soft_contact_damping=2.,
        soft_contact_damping=.3, strain_relaxation_time=.02))
    try:
        mass = provider.model.particle_mass.numpy()
        initial = np.average(provider.state.particle_q.numpy(), axis=0, weights=mass)
        provider.step(nsteps=500)
        state = provider.read_state()
        position = provider.state.particle_q.numpy()
        velocity = provider.state.particle_qd.numpy()
        center = np.average(position, axis=0, weights=mass)
        np.testing.assert_allclose(center[:2], initial[:2], atol=.01)
        assert .56 < center[2] < initial[2]
        assert float(np.sum(mass[:, None] * velocity ** 2) / 2) < 1.e-4
        assert state['minimum_tet_volume_ratio'] > .5
        assert state['max_soft_penetration'] < .001
        count = state['soft_contact_count']
        assert count > 0
        np.testing.assert_array_equal(provider.solver.body_particle_contact_material_kd.numpy()[:count], 2.)
    finally:
        provider.close()


@pytest.mark.skipif(os.environ.get('GOBOT_RUN_NEWTON_GPU_TEST') != '1', reason='explicit CUDA opt-in')
def test_cuda_unattended_yellow_mailer_stays_quiet_after_initial_settling(monkeypatch, record_property):
    """The old 1.95 mm seam developed growing motion after about four seconds."""
    from dataclasses import replace
    monkeypatch.syspath_prepend(str(EXAMPLE))
    from conveyor_newton_runtime import default_config, prepare_snapshot
    from conveyor_newton_batch import TrialMetrics
    context = gobot.app.create_context()
    try:
        context.set_project_path(str(EXAMPLE))
        context.load_scene('res://conveyor_packages.jscn')
        snapshot = prepare_snapshot(context.compile_physics_scene_snapshot())
    finally:
        context.clear_scene()
    snapshot['robots'] = [r for r in snapshot['robots'] if r['name'] in ('warehouse_frame', 'conveyor')]
    snapshot['deformables'] = [b for b in snapshot['deformables'] if b['name'].startswith('soft_pouch_yellow')]
    provider = NewtonVBDProvider(snapshot, config=replace(default_config(),
        rigid_contact_capacity=2048, soft_contact_capacity=32768, body_particle_contact_capacity=16384))
    metrics = TrialMetrics(snapshot)
    try:
        mass = provider.model.particle_mass.numpy().astype(np.float64)
        kinetic_samples = []
        # Sample throughout eight seconds, including the delayed instability
        # window. A quiet final frame alone can hide a large earlier excursion.
        for _ in range(200):
            provider.step(nsteps=20)
            state = provider.read_state()
            metrics.update(state, 'settle_after_release')
            velocity = provider.state.particle_qd.numpy().astype(np.float64)
            kinetic_samples.append((state['time'], float(np.sum(mass[:, None] * velocity ** 2) / 2)))
        # This is motion energy, not a total-energy/conservation calculation:
        # gravity, elastic strain and contact potential are not included.
        record_property('kinetic_energy_samples_s_J', kinetic_samples)
        assert max(energy for t, energy in kinetic_samples if t >= 1.) < 1.e-6
        report = metrics.report()
        assert report['acceptance']['unattended_parcel_stability'], report['unattended_parcel']
        assert report['minimum_tet_volume_ratio'] > .5
        assert report['maximum_soft_penetration_m'] < .001
    finally:
        provider.close()


@pytest.mark.skipif(os.environ.get('GOBOT_RUN_NEWTON_GPU_TEST') != '1', reason='explicit CUDA opt-in')
def test_cuda_carton_drop_dissipates_impact_energy(monkeypatch, legacy_conveyor_snapshot):
    from dataclasses import replace
    from scipy.spatial.transform import Rotation
    monkeypatch.syspath_prepend(str(EXAMPLE))
    from conveyor_newton_runtime import default_config
    snapshot = legacy_conveyor_snapshot
    snapshot['robots'] = [r for r in snapshot['robots'] if not r['name'].startswith('leap_')]
    snapshot['deformables'] = []
    provider = NewtonVBDProvider(snapshot, config=replace(default_config(), rigid_contact_capacity=2048,
                                              soft_contact_capacity=64, body_particle_contact_capacity=64))
    cartons = [r for r in snapshot['robots'] if r['name'] in ('carton_wide', 'carton_tall')]
    impacted = set()
    rebound = {r['name']: 0. for r in cartons}
    try:
        provider.set_surface_velocity('conveyor', 'belt_surface', (0., 0., 0.))
        for _ in range(1000):
            provider.step()
            poses = provider.state.body_q.numpy()
            for robot in cartons:
                link = robot['links'][0]
                body = provider.compiler.links[(robot['name'], link['name'])]
                rotation = Rotation.from_quat(poses[body, 3:]).as_matrix()
                clearance = poses[body, 2] - np.abs(rotation[2]) @ np.asarray(link['shapes'][0]['size']) / 2 - .56
                assert clearance > -.002
                if clearance < .002:
                    impacted.add(robot['name'])
                if robot['name'] in impacted:
                    rebound[robot['name']] = max(rebound[robot['name']], clearance)
        assert len(impacted) == 2
        assert rebound['carton_wide'] < .01
        assert rebound['carton_tall'] < .025
        velocity = provider.state.body_qd.numpy()
        for robot in cartons:
            body = provider.compiler.links[(robot['name'], robot['links'][0]['name'])]
            assert np.linalg.norm(velocity[body, :3]) < .02
    finally:
        provider.close()


@pytest.mark.skipif(os.environ.get('GOBOT_RUN_NEWTON_GPU_TEST') != '1', reason='explicit CUDA opt-in')
def test_cuda_conveyor_articulation_and_async_scene_lifecycle(monkeypatch):
    import time
    monkeypatch.syspath_prepend(str(EXAMPLE))
    monkeypatch.setenv('GOBOT_CONVEYOR_BACKEND', 'newton')
    from conveyor_packages_play import Script
    context = gobot.app.create_context()
    context.set_project_path(str(EXAMPLE))
    root = context.load_scene('res://conveyor_packages.jscn')
    script = Script()
    script._attach(root, root, context)
    script._ready()
    play = script._newton_play.play
    runtime = script._newton_play.runtime
    def complete():
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            result = play._poll()
            if result is not None:
                assert not result.error, result.error
                assert not result.presentation_error, result.presentation_error
                play.sync_scene()
                return result
            time.sleep(.005)
        raise AssertionError('Newton runtime did not finish within 90 seconds')
    try:
        ready = complete()
        assert runtime.info.provider_name == 'NewtonVBD'
        fields = ready.snapshot.fields
        initial = {name: np.asarray(ready.snapshot.buffer(name)).copy() for name in fields}
        runtime.subscribe(fields, environments=(0,), max_hz=1.e9)
        assert complete().operation == 'subscribe'
        for _ in range(40):
            assert play._step(.002)
            stepped = complete()
        script._process(.016)
        palm_field = 'robot.openarm_sharpa.link_pose'
        # A stationary hand must not spin as quaternion signs cross zero.
        q = np.asarray(stepped.snapshot.buffer(palm_field))[0, :, 3:]
        rest = initial[palm_field][0, :, 3:]
        assert np.min(np.abs(np.sum(q * rest, axis=1))) > .995
        play.reset()
        reset = complete()
        assert reset.clocks[0].tick == 0
        for name in fields:
            np.testing.assert_allclose(reset.snapshot.buffer(name), initial[name], atol=1.e-6)
        assert root.find('soft_mailer_blue').surface_mesh.vertex_count == 1820
    finally:
        script._exit_tree()
        context.clear_scene()


def _articulated_and_soft_snapshot():
    """Small fixed-support soft block + 1-DOF position-driven revolute arm for lifecycle tests."""
    snapshot = _small_snapshot()
    snapshot['robots'].append({
        'name': 'arm',
        'standalone_rigid_body': False,
        'links': [
            {
                'name': 'base',
                'global_transform': {'matrix': np.eye(4).tolist()},
                'mass': 0.0,
                'center_of_mass': [0.0, 0.0, 0.0],
                'inertia_diagonal': [0.0, 0.0, 0.0],
                'inertia_off_diagonal': [0.0, 0.0, 0.0],
                'inertia_orientation': [1.0, 0.0, 0.0, 0.0],
                'shapes': [],
            },
            {
                'name': 'tip',
                'global_transform': {'matrix': [[1., 0., 0., 0.3],
                                                [0., 1., 0., 0.0],
                                                [0., 0., 1., 0.2],
                                                [0., 0., 0., 1.0]]},
                'mass': 0.5,
                'center_of_mass': [0.0, 0.0, 0.0],
                'inertia_diagonal': [0.005, 0.005, 0.005],
                'inertia_off_diagonal': [0.0, 0.0, 0.0],
                'inertia_orientation': [1.0, 0.0, 0.0, 0.0],
                'shapes': [],
            },
        ],
        'joints': [
            {
                'name': 'hinge',
                'parent_link': 'base',
                'child_link': 'tip',
                'type': 1,
                'axis': [0.0, 1.0, 0.0],
                'global_transform': {'matrix': [[1., 0., 0., 0.25],
                                                [0., 1., 0., 0.0],
                                                [0., 0., 1., 0.2],
                                                [0., 0., 0., 1.0]]},
                'joint_position': 0.0,
                'lower_limit': -1.5,
                'upper_limit': 1.5,
                'drive_mode': 2,
                'drive_stiffness': 120.0,
                'drive_damping': 6.0,
                'damping': 0.5,
                'effort_limit': 1.0,
                'force_lower_limit': 0.0,
                'force_upper_limit': 0.0,
                'velocity_limit': 10.0,
            },
        ],
    })
    return snapshot


@pytest.mark.skipif(os.environ.get('GOBOT_RUN_NEWTON_GPU_TEST') != '1', reason='explicit CUDA opt-in')
def test_cuda_rigid_soft_stiffness_override_and_dat_self_contact_lifecycle():
    from scipy.sparse import csr_matrix

    # 1. Verify rigid_soft_contact_stiffness overrides BOTH penalty_k and material_ke
    #    (while None retains Newton's arithmetic mean of shape ke=2e5 and soft ke=1e3).
    snap = _small_snapshot()
    for override, expected_ke in ((None, 100500.0), (2000.0, 2000.0)):
        cfg = NewtonVBDConfig(
            substeps=4,
            rigid_soft_contact_stiffness=override,
            rigid_soft_contact_damping=2.0,
            self_contact=False,
            rigid_contact_capacity=128,
            soft_contact_capacity=4096,
            body_particle_contact_capacity=4096,
        )
        provider = NewtonVBDProvider(snap, config=cfg)
        try:
            provider.step(nsteps=100)
            state = provider.read_state()
            count = state['soft_contact_count']
            assert count > 0
            np.testing.assert_array_equal(provider.solver.body_particle_contact_penalty_k.numpy()[:count], expected_ke)
            np.testing.assert_array_equal(provider.solver.body_particle_contact_material_ke.numpy()[:count], expected_ke)
            np.testing.assert_array_equal(provider.solver.body_particle_contact_material_kd.numpy()[:count], 2.0)
        finally:
            provider.close()

    # 2. Verify rigid_soft_dat=True with self_contact=True resolves pipeline detector,
    #    symmetrizes edge_filtering_list, uses contacts.soft_self_contact_data, steps under
    #    CUDA graph capture, and resets cleanly.
    film_snap = _small_snapshot()
    nx, ny = 6, 5
    vertices = [[.01 * x - .025, .01 * y - .02, .015 + .001 * ((x + y) % 2)]
                for y in range(ny) for x in range(nx)]
    triangles = []
    for y in range(ny - 1):
        for x in range(nx - 1):
            a = y * nx + x
            triangles.extend((a, a + 1, a + nx, a + 1, a + nx + 1, a + nx))
    film_snap['deformables'][0].update(
        model=1,
        vertices=vertices,
        triangles=triangles,
        tetrahedra=[],
        thickness=.0002,
        bending_stiffness=.0005,
        self_collision_enabled=True,
    )
    dat_cfg = NewtonVBDConfig(
        substeps=4,
        rigid_soft_dat=True,
        rigid_soft_contact_stiffness=2000.0,
        rigid_soft_contact_damping=2.0,
        self_contact=True,
        capture_graph=True,
        rigid_contact_capacity=128,
        soft_contact_capacity=4096,
        body_particle_contact_capacity=4096,
    )
    dat_provider = NewtonVBDProvider(film_snap, config=dat_cfg)
    try:
        assert dat_provider.graph_captured
        detector = dat_provider._self_contact_detector()
        assert detector is dat_provider.pipeline._soft_self_contact_detector
        assert dat_provider._self_contact_info() is dat_provider.contacts.soft_self_contact_data
        # Edge-edge exclusion matrix must be strictly reciprocal on the DAT path as well.
        indices = detector.edge_filtering_list.numpy()
        offsets = detector.edge_filtering_list_offsets.numpy()
        mat = csr_matrix((np.ones(len(indices), dtype=np.int8), indices, offsets),
                         shape=(dat_provider.model.edge_count, dat_provider.model.edge_count))
        assert (mat - mat.T).nnz == 0

        initial = dat_provider.snapshot_arrays(dat_provider.scene_fields, (0,))
        dat_provider.step(nsteps=140)
        state = dat_provider.read_state()
        dat_count = state['soft_contact_count']
        assert dat_count > 0
        assert state['max_soft_penetration'] < .002
        np.testing.assert_array_equal(dat_provider.solver.body_particle_contact_penalty_k.numpy()[:dat_count], 2000.0)
        np.testing.assert_array_equal(dat_provider.solver.body_particle_contact_material_ke.numpy()[:dat_count], 2000.0)
        np.testing.assert_array_equal(dat_provider.solver.body_particle_contact_material_kd.numpy()[:dat_count], 2.0)
        usage = dat_provider.capacity_usage()
        assert usage['soft_contacts']['peak'] >= usage['soft_contacts']['current'] > 0
        assert usage['soft_contacts']['overflowed'] is False
        assert usage['vertex_colliding_triangles']['capacity'] > 0
        assert usage['edge_colliding_edges']['capacity'] > 0

        # Transient self-contact overflow latched on GPU must surface even when current counts are zero.
        dat_info = dat_provider._self_contact_info()
        dat_info.vertex_colliding_triangles_count.zero_()
        dat_provider.self_contact_overflow.assign(np.array([1, 0, 0], dtype=np.int32))
        assert dat_provider.capacity_usage()['vertex_colliding_triangles']['overflowed'] is True
        with pytest.raises(RuntimeError, match='vertex_colliding_triangles capacity exhausted'):
            dat_provider.read_state()

        dat_provider.reset()
        restored = dat_provider.snapshot_arrays(dat_provider.scene_fields, (0,))
        for field in initial:
            np.testing.assert_array_equal(initial[field], restored[field])
        usage_after_reset = dat_provider.capacity_usage()
        assert usage_after_reset['soft_contacts']['current'] == 0
        assert usage_after_reset['soft_contacts']['peak'] == 0
        assert usage_after_reset['vertex_colliding_triangles']['overflowed'] is False
    finally:
        dat_provider.close()


@pytest.mark.skipif(os.environ.get('GOBOT_RUN_NEWTON_GPU_TEST') != '1', reason='explicit CUDA opt-in')
def test_cuda_reset_graph_parity_joint_gains_capacity_peaks_and_close_cleanup():
    snapshot = _articulated_and_soft_snapshot()
    dt_micro = 0.002 / 4

    # 1. Fixed-support graph vs non-graph reset parity across immediate read, first microstep,
    #    odd microsteps, even microsteps, double reset, and joint-gain restoration.
    ref_positions_by_mode = []
    for capture_graph in (False, True):
        cfg = NewtonVBDConfig(
            substeps=4,
            capture_graph=capture_graph,
            self_contact=False,
            rigid_soft_contact_stiffness=2000.0,
            rigid_soft_contact_damping=2.0,
            rigid_contact_capacity=128,
            soft_contact_capacity=4096,
            body_particle_contact_capacity=4096,
        )
        provider = NewtonVBDProvider(snapshot, config=cfg)
        try:
            # Immediate read after reset & clean zeroed capacity usage.
            provider.reset()
            st0 = provider.read_state()
            assert st0['time'] == 0.0
            assert provider.state is provider._initial_states[0]
            assert provider.next_state is provider._initial_states[1]
            u0 = provider.capacity_usage()
            assert u0['soft_contacts']['current'] == 0 and u0['soft_contacts']['peak'] == 0
            assert u0['rigid_contacts']['current'] == 0 and u0['rigid_contacts']['peak'] == 0

            # First microstep after reset + baseline 25-step trajectory.
            provider.advance_microstep(dt_micro)
            assert provider.microsteps == 1
            first_micro_q = provider.read_state()['deformables']['soft']['positions']
            provider.reset()
            provider.step(nsteps=25)
            ref_q = provider.read_state()['deformables']['soft']['positions']
            ref_positions_by_mode.append(ref_q)

            # Drive joint hard enough to trigger effort-limit gain scaling, then reset and verify
            # baseline joint_target_ke / joint_target_kd are immediately restored before stepping.
            baseline_ke = provider.model.joint_target_ke.numpy().copy()
            baseline_kd = provider.model.joint_target_kd.numpy().copy()
            provider.set_joint_position_targets('arm', ['hinge'], [1.4])
            provider.step(nsteps=5)
            assert float(provider.model.joint_target_ke.numpy()[0]) < float(baseline_ke[0])

            # Odd microsteps (1, 3) + even microsteps (2) + double reset must restore exact parity.
            for odd_or_even in (1, 3, 2):
                for _ in range(odd_or_even):
                    provider.advance_microstep(dt_micro)
                provider.reset()
                assert provider.state is provider._initial_states[0]
                assert provider.next_state is provider._initial_states[1]
                np.testing.assert_allclose(provider.model.joint_target_ke.numpy(), baseline_ke, atol=1.e-6)
                np.testing.assert_allclose(provider.model.joint_target_kd.numpy(), baseline_kd, atol=1.e-6)
                provider.advance_microstep(dt_micro)
                np.testing.assert_allclose(
                    provider.read_state()['deformables']['soft']['positions'], first_micro_q, atol=2.e-6,
                )
                provider.reset()
                provider.reset()  # Consecutive double reset
                provider.step(nsteps=25)
                np.testing.assert_allclose(
                    provider.read_state()['deformables']['soft']['positions'], ref_q, atol=2.e-6,
                )

            # Device-side peak tracking catches transient contact peaks and overflows even if current == 0.
            provider.reset()
            provider.step(nsteps=80)
            usage_mid = provider.capacity_usage()
            assert usage_mid['soft_contacts']['peak'] > 0
            provider.step(nsteps=70)
            usage = provider.capacity_usage()
            assert usage['soft_contacts']['peak'] >= usage['soft_contacts']['current'] > 0
            assert usage['soft_contacts']['overflowed'] is False
            # Simulate a transient overflow latched in device-side peak accumulator while current == 0.
            provider.contacts.soft_contact_count.zero_()
            provider.peak_contact_counts.assign(
                np.array([0, cfg.soft_contact_capacity, 0, 0], dtype=np.int32)
            )
            assert provider.capacity_usage()['soft_contacts']['overflowed'] is True
            with pytest.raises(RuntimeError, match='soft contact capacity exhausted'):
                provider.read_state()
            provider.peak_contact_counts.assign(
                np.array([0, 0, int(provider.solver.body_body_contact_buffer_pre_alloc) + 1, 0], dtype=np.int32)
            )
            assert provider.capacity_usage()['body_body_contacts']['overflowed'] is True
            with pytest.raises(RuntimeError, match='per-body rigid contact capacity exhausted'):
                provider.read_state()
            provider.peak_contact_counts.assign(
                np.array([0, 0, 0, cfg.body_particle_contact_capacity + 1], dtype=np.int32)
            )
            assert provider.capacity_usage()['body_particle_contacts']['overflowed'] is True
            with pytest.raises(RuntimeError, match='per-body soft contact capacity exhausted'):
                provider.read_state()
            provider.reset()
            assert provider.capacity_usage()['soft_contacts']['overflowed'] is False
            assert provider.capacity_usage()['body_body_contacts']['overflowed'] is False
            assert provider.capacity_usage()['body_particle_contacts']['overflowed'] is False
        finally:
            provider.close()
            # Idempotent second close and full heavy GPU reference release.
            provider.close()
            assert provider.closed is True
            assert provider.graphs == []
            assert provider.graph_states == []
            assert provider._initial_states is None
            assert provider.solver is None
            assert provider.pipeline is None
            assert provider.model is None
            assert provider.compiler.model is None
            assert provider.compiler.meshes == {}
            with pytest.raises(RuntimeError, match='closed'):
                provider.capacity_usage()

    np.testing.assert_allclose(*ref_positions_by_mode, atol=2.e-6)

    # 2. Repeated create -> step -> close cycles must not leak GPU memory monotonically.
    import gc
    import warp as wp
    dev = wp.get_device('cuda:0')
    pool_after_cycles = []
    used_after_cycles = []
    for _ in range(4):
        p = NewtonVBDProvider(
            snapshot,
            config=NewtonVBDConfig(
                substeps=4,
                self_contact=False,
                rigid_soft_contact_stiffness=2000.0,
                rigid_soft_contact_damping=2.0,
                rigid_contact_capacity=128,
                soft_contact_capacity=4096,
                body_particle_contact_capacity=4096,
            ),
        )
        p.step(nsteps=10)
        p.close()
        del p
        gc.collect()
        wp.synchronize_device('cuda:0')
        pool_after_cycles.append(int(wp.get_mempool_used_mem_current('cuda:0')))
        used_after_cycles.append(int(dev.total_memory - dev.free_memory))
    # After warm-up on cycle 0, Warp's live mempool usage and device usage must stay flat.
    assert max(pool_after_cycles[1:]) - min(pool_after_cycles[1:]) < 8 * 1024 * 1024
    assert max(used_after_cycles[1:]) - min(used_after_cycles[1:]) < 64 * 1024 * 1024


@pytest.mark.skipif(os.environ.get('GOBOT_RUN_NEWTON_GPU_TEST') != '1', reason='explicit CUDA opt-in')
def test_cuda_deterministic_modes_global_isolation_and_real_overflow_capture():
    import warp as wp
    from gobot.sim.providers import _newton_vbd_kernels as kernels

    wp.init()
    snap_film = _small_snapshot()
    nx, ny = 6, 5
    verts = [[.01 * x - .025, .01 * y - .02, .015 + .001 * ((x + y) % 2)]
             for y in range(ny) for x in range(nx)]
    tris = []
    for y in range(ny - 1):
        for x in range(nx - 1):
            a = y * nx + x
            tris.extend((a, a + 1, a + nx, a + 1, a + nx + 1, a + nx))
    snap_film['deformables'][0].update(
        model=1, vertices=verts, triangles=tris, tetrahedra=[],
        thickness=.0002, bending_stiffness=.0005, self_collision_enabled=True,
    )

    # 1. Global wp.config.deterministic must never leak into deterministic='none' (neither graphed
    #    nor non-graphed), must not trigger graph-capture OOM, and must be restored unchanged.
    saved_mode = wp.config.deterministic
    saved_max_records = wp.config.deterministic_max_records
    try:
        wp.config.deterministic = wp.DeterministicMode.RUN_TO_RUN
        wp.config.deterministic_max_records = 7
        for capture_graph in (True, False):
            p = NewtonVBDProvider(
                snap_film,
                config=NewtonVBDConfig(
                    substeps=4, self_contact=True, capture_graph=capture_graph, deterministic='none',
                    rigid_soft_contact_stiffness=8000., rigid_soft_contact_damping=.5,
                    strain_relaxation_time=.002, membrane_strain_relaxation_time=0., bending_relaxation_time=.04,
                    rigid_contact_capacity=128, soft_contact_capacity=4096, body_particle_contact_capacity=4096,
                ),
            )
            try:
                assert wp.config.deterministic == wp.DeterministicMode.RUN_TO_RUN
                assert wp.config.deterministic_max_records == 7
                assert p.graph_captured is capture_graph
                assert p.pipeline.deterministic is False
                assert p.solver._particle_contact_use_gather is False
                assert wp.get_module_options(kernels)['deterministic'] == wp.DeterministicMode.NOT_GUARANTEED
                # Verify membrane vs bending damping split on compiled cloth arrays.
                np.testing.assert_array_equal(p.model.tri_materials.numpy()[:, 2], 0.0)
                eb = p.model.edge_bending_properties.numpy()
                np.testing.assert_allclose(eb[:, 1], eb[:, 0] * 0.04, rtol=1.e-6)
                p.step(nsteps=15)
                assert wp.config.deterministic == wp.DeterministicMode.RUN_TO_RUN
                assert wp.config.deterministic_max_records == 7
            finally:
                p.close()
    finally:
        wp.config.deterministic = saved_mode
        wp.config.deterministic_max_records = saved_max_records

    # 2. Explicit 'contacts' mapping enables CollisionPipeline sorting while keeping fast non-gather VBD + graph.
    p_contacts = NewtonVBDProvider(
        snap_film,
        config=NewtonVBDConfig(
            substeps=4, self_contact=True, capture_graph=True, deterministic='contacts',
            rigid_soft_contact_stiffness=8000., rigid_soft_contact_damping=.5,
            rigid_contact_capacity=128, soft_contact_capacity=4096, body_particle_contact_capacity=4096,
        ),
    )
    try:
        assert p_contacts.graph_captured is True
        assert p_contacts.pipeline.deterministic is True
        assert p_contacts.solver._particle_contact_use_gather is False
        p_contacts.step(nsteps=20)
    finally:
        p_contacts.close()

    # 3. Resting cloth with self-contact achieves bitwise repeatability under both run_to_run and gpu_to_gpu.
    for mode, expected_wp in (('run_to_run', wp.DeterministicMode.RUN_TO_RUN),
                              ('gpu_to_gpu', wp.DeterministicMode.GPU_TO_GPU)):
        runs = []
        for _ in range(2):
            p = NewtonVBDProvider(
                snap_film,
                config=NewtonVBDConfig(
                    substeps=4, self_contact=True, capture_graph=False, deterministic=mode,
                    rigid_soft_contact_stiffness=8000., rigid_soft_contact_damping=.5,
                    rigid_contact_capacity=128, soft_contact_capacity=4096, body_particle_contact_capacity=4096,
                ),
            )
            try:
                assert p.pipeline.deterministic is True
                assert p.solver._particle_contact_use_gather is True
                assert wp.get_module_options(kernels)['deterministic'] == expected_wp
                p.step(nsteps=40)
                st = p.read_state()
                runs.append((
                    st['deformables']['soft']['positions'],
                    st['deformables']['soft']['velocities'],
                    st['deformables']['soft']['contact_forces'],
                ))
            finally:
                p.close()
        for a, b in zip(runs[0], runs[1], strict=True):
            np.testing.assert_array_equal(a, b)

    # 4. Moving belt with dynamic rigid carton + soft block under run_to_run + graph (self_contact=False):
    #    rigid contact sorting + deterministic rigid_belt_load give bitwise-exact rigid body motion;
    #    soft body stays tightly bounded (Newton 1.7 soft_contacts_sdf does not sort soft contact slots).
    snap_belt = _small_snapshot()
    mat = deepcopy(snap_belt['robots'][0]['links'][0]['shapes'][0]['material'])
    snap_belt['robots'].append({
        'name': 'carton', 'standalone_rigid_body': True,
        'links': [{
            'name': 'body',
            'global_transform': {'matrix': [[1., 0., 0., 0.14], [0., 1., 0., 0.], [0., 0., 1., 0.045], [0., 0., 0., 1.]]},
            'mass': 0.5, 'center_of_mass': [0., 0., 0.],
            'inertia_diagonal': [0.0005, 0.0005, 0.0005],
            'inertia_off_diagonal': [0., 0., 0.], 'inertia_orientation': [1., 0., 0., 0.],
            'shapes': [{
                'name': 'box', 'path': '/root/VBDRegression/carton/body/box', 'type': 1, 'size': [0.08, 0.08, 0.08],
                'transform': {'matrix': [[1., 0., 0., 0.14], [0., 1., 0., 0.], [0., 0., 1., 0.045], [0., 0., 0., 1.]]},
                'collision_layer': 1, 'collision_mask': 1, 'rest_offset': 0., 'contact_offset': 0.002,
                'disabled': False, 'material': mat,
            }],
        }], 'joints': [],
    })
    belt_runs = []
    for _ in range(2):
        p = NewtonVBDProvider(
            snap_belt,
            config=NewtonVBDConfig(
                substeps=4, self_contact=False, capture_graph=True, deterministic='run_to_run',
                rigid_soft_contact_stiffness=8000., rigid_soft_contact_damping=.5,
                rigid_contact_capacity=256, soft_contact_capacity=4096, body_particle_contact_capacity=4096,
            ),
        )
        try:
            assert p.graph_captured is True
            p.set_surface_velocity('ground', 'support', (0.15, 0., 0.))
            p.step(nsteps=100)
            st = p.read_state()
            belt_runs.append((st['links']['carton/body'], st['deformables']['soft']['positions']))
        finally:
            p.close()
    np.testing.assert_array_equal(belt_runs[0][0], belt_runs[1][0])
    np.testing.assert_allclose(belt_runs[0][1], belt_runs[1][1], atol=1.e-4)

    # 5. End-to-end real GPU overflow capture through the peak-tracking kernel: intentionally undersize
    #    soft_contact_capacity so actual impact overflows on GPU, then zero current count before read_state().
    p_ovf = NewtonVBDProvider(
        _small_snapshot(),
        config=NewtonVBDConfig(
            substeps=4, self_contact=False, capture_graph=True,
            rigid_soft_contact_stiffness=8000., rigid_soft_contact_damping=.5,
            rigid_contact_capacity=128, soft_contact_capacity=8, body_particle_contact_capacity=4096,
        ),
    )
    try:
        p_ovf.step(nsteps=60)
        # Clear current contact count to prove historical overflow latched by the GPU peak kernel still trips.
        p_ovf.contacts.soft_contact_count.zero_()
        usage = p_ovf.capacity_usage()
        assert usage['soft_contacts']['current'] == 0
        assert usage['soft_contacts']['peak'] >= 8
        assert usage['soft_contacts']['overflowed'] is True
        with pytest.raises(RuntimeError, match='soft contact capacity exhausted'):
            p_ovf.read_state()
        p_ovf.reset()
        usage_reset = p_ovf.capacity_usage()
        assert usage_reset['soft_contacts']['peak'] == 0
        assert usage_reset['soft_contacts']['overflowed'] is False
    finally:
        p_ovf.close()

    # 6. Concurrent GPU providers with mixed determinism modes: init/step/reset serialize safely
    #    without leaking wp.config.deterministic / deterministic_max_records, and captured graph
    #    replays remain lock-free while _WARP_DETERMINISTIC_LOCK is held on another thread.
    import threading
    from gobot.sim.providers.newton_vbd import _WARP_DETERMINISTIC_LOCK

    saved_mode = wp.config.deterministic
    saved_max_records = wp.config.deterministic_max_records
    try:
        wp.config.deterministic = wp.DeterministicMode.NOT_GUARANTEED
        wp.config.deterministic_max_records = 9
        snap_det = _small_snapshot()
        snap_fast = deepcopy(snap_det)
        barrier = threading.Barrier(2)
        errors = []
        providers = {}

        def worker(tag, snap_arg, cfg):
            try:
                barrier.wait(timeout=10.0)
                p = NewtonVBDProvider(snap_arg, config=cfg)
                providers[tag] = p
                p.step(nsteps=10)
                p.reset()
                p.step(nsteps=10)
                assert np.isfinite(p.read_state()['deformables']['soft']['positions']).all()
            except BaseException as exc:  # pragma: no cover - surfaced below
                errors.append((tag, exc))

        cfg_det = NewtonVBDConfig(
            substeps=4, self_contact=False, capture_graph=False, deterministic='run_to_run',
            rigid_soft_contact_stiffness=8000., rigid_soft_contact_damping=.5,
            rigid_contact_capacity=128, soft_contact_capacity=4096, body_particle_contact_capacity=4096,
        )
        cfg_fast = NewtonVBDConfig(
            substeps=4, self_contact=False, capture_graph=True, deterministic='none',
            rigid_soft_contact_stiffness=8000., rigid_soft_contact_damping=.5,
            rigid_contact_capacity=128, soft_contact_capacity=4096, body_particle_contact_capacity=4096,
        )
        t_det = threading.Thread(target=worker, args=('det', snap_det, cfg_det))
        t_fast = threading.Thread(target=worker, args=('fast', snap_fast, cfg_fast))
        t_det.start()
        t_fast.start()
        t_det.join(timeout=60.0)
        t_fast.join(timeout=60.0)
        try:
            assert not t_det.is_alive() and not t_fast.is_alive()
            assert not errors, errors
            assert wp.config.deterministic == wp.DeterministicMode.NOT_GUARANTEED
            assert wp.config.deterministic_max_records == 9
            assert providers['fast'].graph_captured is True
            # Verify real captured CUDA graph replay does not block on _WARP_DETERMINISTIC_LOCK.
            lock_held = threading.Event()
            release_lock = threading.Event()

            def hold_lock():
                with _WARP_DETERMINISTIC_LOCK:
                    lock_held.set()
                    assert release_lock.wait(timeout=5.0)

            holder = threading.Thread(target=hold_lock)
            holder.start()
            assert lock_held.wait(timeout=5.0)
            try:
                res = providers['fast'].advance_microstep(cfg_fast.fixed_time_step / cfg_fast.substeps)
                assert len(res) == 1 and res[0].completed is True
            finally:
                release_lock.set()
                holder.join(timeout=5.0)
                assert not holder.is_alive()
        finally:
            for p in providers.values():
                p.close()
    finally:
        wp.config.deterministic = saved_mode
        wp.config.deterministic_max_records = saved_max_records


@pytest.mark.skipif(os.environ.get('GOBOT_RUN_NEWTON_GPU_TEST') != '1', reason='explicit CUDA opt-in')
def test_cuda_in_process_cross_scene_carton_blue_yellow_stability(monkeypatch, legacy_conveyor_snapshot):
    """In-process Carton -> Blue -> Yellow scene transitions with dirty VRAM must keep Yellow quiet."""
    from dataclasses import replace
    import gc
    import warp as wp

    monkeypatch.syspath_prepend(str(EXAMPLE))
    from conveyor_newton_batch import TrialMetrics
    from conveyor_newton_runtime import default_config, prepare_snapshot

    # 1. Rigid carton drop + moving belt in the same process.
    carton_snap = deepcopy(legacy_conveyor_snapshot)
    carton_snap['robots'] = [
        r for r in carton_snap['robots']
        if r['name'] in ('warehouse_frame', 'conveyor', 'carton_wide', 'carton_tall')
    ]
    carton_snap['deformables'] = []
    p_carton = NewtonVBDProvider(
        carton_snap,
        config=replace(
            default_config(),
            rigid_contact_capacity=2048, soft_contact_capacity=64, body_particle_contact_capacity=64,
        ),
    )
    try:
        p_carton.set_surface_velocity('conveyor', 'belt_surface', (0.15, 0., 0.))
        p_carton.step(nsteps=250)
        st_carton = p_carton.read_state()
        assert np.isfinite(p_carton.state.body_q.numpy()).all()
        assert np.isfinite(p_carton.state.body_qd.numpy()).all()
        assert not any(v['overflowed'] for v in p_carton.capacity_usage().values())
        assert st_carton['time'] == pytest.approx(0.5)
    finally:
        p_carton.close()

    # 2. Blue film/contents soft parcel in the same process.
    blue_snap = deepcopy(legacy_conveyor_snapshot)
    blue_snap['robots'] = [r for r in blue_snap['robots'] if r['name'] in ('warehouse_frame', 'conveyor')]
    blue_snap['deformables'] = [b for b in blue_snap['deformables'] if b['name'].startswith('soft_mailer_blue')]
    p_blue = NewtonVBDProvider(
        blue_snap,
        config=replace(
            default_config(),
            rigid_contact_capacity=2048, soft_contact_capacity=32768, body_particle_contact_capacity=16384,
        ),
    )
    try:
        p_blue.set_surface_velocity('conveyor', 'belt_surface', (0.12, 0., 0.))
        p_blue.step(nsteps=250)
        st_blue = p_blue.read_state()
        assert np.isfinite(p_blue.state.particle_q.numpy()).all()
        assert st_blue['minimum_tet_volume_ratio'] > .5
        assert st_blue['max_soft_penetration'] < .001
        assert not any(v['overflowed'] for v in p_blue.capacity_usage().values())
    finally:
        p_blue.close()

    # 3. Churn non-zero GPU arrays in Warp's mempool before building the yellow mailer.
    wp.init()
    rng = np.random.default_rng(2026)
    dirty_bufs = [
        wp.array(rng.standard_normal((8_000_000,), dtype=np.float32), dtype=float, device='cuda:0')
        for _ in range(4)
    ]
    wp.synchronize_device('cuda:0')
    del dirty_bufs
    gc.collect()

    # 4. Unattended yellow mailer with frozen production config, unchanged sampling period (20 ticks),
    #    unchanged quiet window start (t >= 1.0 s), and unchanged TrialMetrics hard thresholds (duration >= 2.0 s).
    context = gobot.app.create_context()
    try:
        context.set_project_path(str(EXAMPLE))
        context.load_scene('res://conveyor_packages.jscn')
        yellow_snap = prepare_snapshot(context.compile_physics_scene_snapshot())
    finally:
        context.clear_scene()
    yellow_snap['robots'] = [r for r in yellow_snap['robots'] if r['name'] in ('warehouse_frame', 'conveyor')]
    yellow_snap['deformables'] = [b for b in yellow_snap['deformables'] if b['name'].startswith('soft_pouch_yellow')]
    p_yellow = NewtonVBDProvider(
        yellow_snap,
        config=replace(
            default_config(),
            rigid_contact_capacity=2048, soft_contact_capacity=32768, body_particle_contact_capacity=16384,
        ),
    )
    metrics = TrialMetrics(yellow_snap)
    try:
        mass = p_yellow.model.particle_mass.numpy().astype(np.float64)
        kinetic_samples = []
        # 76 * 20 ticks = 3.04 s total -> 2.04 s (>= 2.0 s) quiet window starting at t = 1.0 s.
        for _ in range(76):
            p_yellow.step(nsteps=20)
            st_yellow = p_yellow.read_state()
            metrics.update(st_yellow, 'settle_after_release')
            velocity = p_yellow.state.particle_qd.numpy().astype(np.float64)
            kinetic_samples.append((st_yellow['time'], float(np.sum(mass[:, None] * velocity ** 2) / 2)))
        assert max(energy for t, energy in kinetic_samples if t >= 1.) < 1.e-6
        report = metrics.report()
        assert report['acceptance']['unattended_parcel_stability'], report['unattended_parcel']
        assert report['minimum_tet_volume_ratio'] > .5
        assert report['maximum_soft_penetration_m'] < .001
        assert not any(v['overflowed'] for v in p_yellow.capacity_usage().values())
        p_yellow.reset()
        p_yellow.step(nsteps=20)
        st_post_reset = p_yellow.read_state()
        assert np.isfinite(p_yellow.state.particle_q.numpy()).all()
        assert st_post_reset['minimum_tet_volume_ratio'] > .5
        assert not any(v['overflowed'] for v in p_yellow.capacity_usage().values())
    finally:
        p_yellow.close()
