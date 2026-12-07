"""CPU coverage for Newton conveyor control, metrics, and backend validation."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import sys
import unittest

import numpy as np

PROJECT = Path(__file__).resolve().parents[2] / "examples/conveyor_packages"
sys.path.insert(0, str(PROJECT))
import conveyor_config as config
import conveyor_packages_batch as batch
import conveyor_packages_play as play


class ConveyorTrialTest(unittest.TestCase):
    def test_newton_release_opens_fingers_at_a_fixed_wrist_pose(self):
        from conveyor_newton_runtime import ConveyorNewtonController, OPEN_FINGERS, PINCH_FINGERS
        provider = Mock(tick=0)
        controller = ConveyorNewtonController(provider)
        transfer = next(target for phase, _, target in controller.segments if phase == "transfer")
        start = controller.phase_starts["release"]
        for fraction in (0., .25, .5, .75, 1. - 1.e-8):
            provider.tick += 1
            controller.time = start + .35 * fraction
            controller.step(.002)
            hands = np.array([call.args[2] for call in provider.set_joint_position_targets.call_args_list[-2:]])
            np.testing.assert_allclose(hands[:, :6], transfer[:, :6], atol=1.e-8)
            if fraction == 0.:
                np.testing.assert_allclose(hands[:, 6:], PINCH_FINGERS, atol=1.e-8)
        np.testing.assert_allclose(hands[:, 6:], OPEN_FINGERS, atol=1.e-8)

    def test_newton_belt_runs_while_hands_stay_fixed_during_the_drop(self):
        from conveyor_newton_runtime import ConveyorNewtonController, RUNNING_BELT_SPEED
        provider = Mock(tick=0)
        controller = ConveyorNewtonController(provider)
        starts, elapsed = {}, 0.
        for name, duration, _ in controller.segments:
            starts[name] = elapsed
            elapsed += duration

        def speed_at(time):
            provider.tick += 1
            controller.time = time
            controller.step(.002)
            return provider.set_surface_velocity.call_args.args[2][0]

        self.assertEqual(speed_at(starts["hold"]), 0.)
        self.assertAlmostEqual(speed_at(starts["transfer"] + .25), RUNNING_BELT_SPEED / 2.)
        for phase in ("drop_hover", "release", "drop_settle", "clear", "settle_after_release", "outfeed"):
            self.assertAlmostEqual(speed_at(starts[phase] + .1), RUNNING_BELT_SPEED)
        for phase in ("drop_hover", "release", "drop_settle"):
            time = starts[phase] + .1
            speed_at(time)
            before = np.array([call.args[2] for call in provider.set_joint_position_targets.call_args_list[-2:]])
            speed_at(time + .002)
            after = np.array([call.args[2] for call in provider.set_joint_position_targets.call_args_list[-2:]])
            np.testing.assert_array_equal(after[:, :6], before[:, :6])
        # Editor playback can continue past the recorded trajectory.
        self.assertAlmostEqual(speed_at(controller.duration + .1), RUNNING_BELT_SPEED)
        controller.reset((0,))
        self.assertEqual(provider.set_surface_velocity.call_args.args[2], (0., 0., 0.))
        self.assertEqual(speed_at(0.), 0.)
        drop = ConveyorNewtonController(provider, drop_only=True)
        drop.time = controller.duration + 1.
        provider.tick += 1
        drop.step(.002)
        self.assertEqual(provider.set_surface_velocity.call_args.args[2], (0., 0., 0.))

    def test_newton_running_placement_rejects_a_belt_stopped_until_outfeed(self):
        from conveyor_newton_batch import TrialMetrics
        snapshot = {"deformables": []}
        for running in (False, True):
            metrics = TrialMetrics(snapshot)
            for phase in ("drop_hover", "release", "drop_settle", "clear"):
                metrics.samples.append({"phase": phase, "parcels": {},
                                        "belt_speed_m_s": .12 if running else 0.})
            self.assertEqual(metrics.report()["acceptance"]["running_belt_placement"], running)

    def test_newton_free_drop_requires_airborne_release_and_rejects_relaunch(self):
        from conveyor_newton_batch import TrialMetrics
        snapshot = {"deformables": [{"name": "soft_mailer_blue", "model": 0, "tetrahedra": []}]}

        def landing(*, gap=.19, relaunch=0., top_rebound=0., delayed=False):
            metrics = TrialMetrics(snapshot)
            for t, phase, bottom, top in ((0., "release", .56 + gap, .64 + gap),
                                         (1.2 if delayed else .3, "drop_settle", .561, .641),
                                         (1.6, "drop_settle", .561 + relaunch, .641 + relaunch + top_rebound)):
                q = np.array([[0., .3, bottom], [.2, .5, top]])
                metrics.update({"deformables": {"soft_mailer_blue": {
                    "positions": q, "velocities": np.zeros_like(q)}},
                    "time": metrics.opening_start_time + t, "soft_contact_count": 1,
                    "peak_soft_penetration": 0., "max_soft_penetration": 0.,
                    "minimum_tet_volume_ratio": 1.}, phase)
            return metrics.report()["acceptance"]["free_drop_landing"]

        self.assertTrue(landing())
        self.assertFalse(landing(gap=.001))
        self.assertFalse(landing(relaunch=.02))
        self.assertFalse(landing(top_rebound=.06))
        self.assertFalse(landing(delayed=True))

    def test_newton_belt_markers_use_completed_time_and_restore_on_reset(self):
        from conveyor_newton_runtime import ConveyorNewtonController, scene_sync
        origin_x = .5 * config.BELT_SURFACE_LENGTH - .1
        marker = SimpleNamespace(name="belt_marker_00", path="/root/belt_marker_00",
                                 position=(origin_x, 0., .021), children=[])
        root = SimpleNamespace(name="root", path="/root", children=[marker])
        snapshot = {"robots": [], "deformables": []}
        sync, _ = scene_sync(Mock(), root, snapshot)
        start = ConveyorNewtonController(Mock(tick=0)).phase_starts["transfer"]

        def show(time):
            sync(SimpleNamespace(fields=(), environments=(0,),
                                 clocks=(SimpleNamespace(time=time),)))
            return marker.position[0]

        # Jump straight to a late frame: markers must wrap at the belt end,
        # with the same speed even if intermediate render frames were skipped.
        x = show(start + 2.)
        self.assertLess(x, 0.)
        self.assertAlmostEqual(show(start + 2.5) - x, .12 * .5)
        self.assertAlmostEqual(show(0.), origin_x)
        self.assertEqual(marker.position[1:], (0., .021))
        sync, _ = scene_sync(Mock(), root, snapshot, drop_only=True)
        self.assertAlmostEqual(show(start + 2.), origin_x)

    def test_newton_drop_waits_for_first_flat_landing_without_hiding_later_flutter(self):
        from conveyor_newton_batch import TrialMetrics
        snapshot = {"deformables": [{"name": "soft_mailer_blue", "model": 0, "tetrahedra": []}]}

        def check(*, flutter=False, upright=False, short=False):
            metrics = TrialMetrics(snapshot)
            for t, phase in ((0., "release"), (.4, "clear"), (3., "drop_settle"),
                             (4., "outfeed"), (4.2, "outfeed"), (4.4, "outfeed"),
                             (4.8 if short else 5.4, "outfeed")):
                bottom = .751 if t == 0. else .561
                height = .3 if t < 4. or upright else .08
                q = np.array([[0., .3, bottom], [.2, .5, bottom + height],
                              [.1, .4, bottom + height*.25], [.15, .4, bottom + height*.75]])
                if flutter and t == 4.4:
                    q[2, 2] += .012
                    q[3, 2] -= .012
                metrics.update({"deformables": {"soft_mailer_blue": {
                    "positions": q, "velocities": np.zeros_like(q)}},
                    "time": metrics.opening_start_time + t, "soft_contact_count": 1,
                    "peak_soft_penetration": 0., "max_soft_penetration": 0.,
                    "minimum_tet_volume_ratio": 1.}, phase)
            return metrics.report()

        result = check()
        self.assertTrue(result["acceptance"]["free_drop_landing"])
        self.assertTrue(result["acceptance"]["conveyor_stability"])
        self.assertAlmostEqual(result["conveyor_stability"]["duration_s"], 1.2)
        self.assertFalse(check(flutter=True)["acceptance"]["conveyor_stability"])
        self.assertFalse(check(upright=True)["acceptance"]["conveyor_stability"])
        self.assertFalse(check(short=True)["acceptance"]["conveyor_stability"])

    def test_newton_transfer_rejects_a_bounce_even_when_final_frame_is_flat(self):
        from conveyor_newton_batch import TrialMetrics
        snapshot = {"deformables": [{"name": "soft_mailer_blue", "model": 0, "tetrahedra": []}]}

        def check(*, lift=0., fold=0., vertical_speed=0.):
            metrics = TrialMetrics(snapshot)
            for i, phase in enumerate(("settle_after_release", "outfeed", "outfeed", "outfeed", "outfeed")):
                q = np.array([[i*.15, .3, .561], [i*.15+.2, .5, .641]])
                v = np.tile((.35, 0., 0.), (2, 1))
                if i == 1:
                    q[:, 2] += lift
                    q[1, 2] += fold
                    v[:, 2] = vertical_speed
                metrics.update({"deformables": {"soft_mailer_blue": {"positions": q, "velocities": v}},
                                "time": 21. + i*.5, "soft_contact_count": 1, "peak_soft_penetration": 0.,
                                "max_soft_penetration": 0., "minimum_tet_volume_ratio": 1.}, phase)
            return metrics.report()["acceptance"]["conveyor_stability"]

        self.assertTrue(check())
        self.assertFalse(check(lift=.02))
        self.assertFalse(check(fold=.05))
        self.assertFalse(check(vertical_speed=.4))

    def test_newton_transport_rejects_both_velocity_impulses_and_sustained_flutter(self):
        from conveyor_newton_batch import TrialMetrics
        snapshot = {"deformables": [{"name": "soft_mailer_blue", "model": 0, "tetrahedra": []}]}

        def check(sustained):
            metrics = TrialMetrics(snapshot)
            # A quiet final frame or averaged velocity cannot excuse an
            # earlier contact impulse, even if bounds remain unchanged.
            for i in range(16):
                q = np.array([[i*.01, .3, .561], [i*.01+.2, .5, .641]])
                v = np.tile((.25, 0., .3 if i == 5 or (sustained and i >= 5) else 0.), (2, 1))
                metrics.update({"deformables": {"soft_mailer_blue": {"positions": q, "velocities": v}},
                                "time": 21. + i*.04, "soft_contact_count": 1, "peak_soft_penetration": 0.,
                                "max_soft_penetration": 0., "minimum_tet_volume_ratio": 1.},
                               "settle_after_release" if i == 0 else "outfeed")
            return metrics.report()

        impulse = check(False)
        self.assertFalse(impulse["acceptance"]["conveyor_stability"])
        self.assertAlmostEqual(impulse["conveyor_stability"]["maximum_vertical_rms_speed_m_s"], .3)
        self.assertFalse(check(True)["acceptance"]["conveyor_stability"])

    def test_newton_transport_rejects_local_fold_jump_with_unchanged_bounds(self):
        from conveyor_newton_batch import TrialMetrics
        snapshot = {"deformables": [{"name": "soft_mailer_blue", "model": 0, "tetrahedra": []}]}

        for moving_phase in ("settle_after_release", "outfeed"):
            metrics = TrialMetrics(snapshot)
            q = np.array([[0., .3, .561], [.2, .5, .641], [.1, .4, .59], [.15, .4, .61]])
            for i, phase in enumerate(("settle_after_release", moving_phase, "outfeed")):
                positions = q.copy()
                positions[:, 0] += i * .01
                if i == 1:
                    # Equal opposing displacements preserve center and bounds.
                    positions[2, 2] += .019
                    positions[3, 2] -= .019
                metrics.update({"deformables": {"soft_mailer_blue": {
                    "positions": positions, "velocities": np.zeros_like(q)}},
                    "time": metrics.opening_start_time + i * .04, "soft_contact_count": 1, "peak_soft_penetration": 0.,
                    "max_soft_penetration": 0., "minimum_tet_volume_ratio": 1.}, phase)
            result = metrics.report()
            self.assertAlmostEqual(result["conveyor_stability"]["maximum_top_rise_m"], 0.)
            self.assertAlmostEqual(result["conveyor_stability"]["maximum_center_rise_m"], 0.)
            self.assertFalse(result["acceptance"]["conveyor_stability"])

    def test_newton_transfer_rejects_missed_belt_placement(self):
        from conveyor_newton_batch import TrialMetrics
        snapshot = {"deformables": [{"name": "soft_mailer_blue", "model": 0, "tetrahedra": []}]}

        def transfer(*, y=.4, travel=.3):
            metrics = TrialMetrics(snapshot)
            for time, x in ((22.3, 0.), (23.8, travel)):
                q = np.array([[x - .1, y - .1, .56], [x + .1, y + .1, .64]])
                metrics.update({"deformables": {"soft_mailer_blue": {
                                    "positions": q, "velocities": np.zeros_like(q)}},
                                "time": time, "soft_contact_count": 0, "peak_soft_penetration": 0.,
                                "max_soft_penetration": 0., "minimum_tet_volume_ratio": 1.}, "outfeed")
            return metrics.report()["acceptance"]["conveyor_transfer"]

        self.assertTrue(transfer())
        self.assertFalse(transfer(travel=0.))
        self.assertFalse(transfer(y=-.4))

    def test_newton_unattended_parcel_rejects_late_motion(self):
        from conveyor_newton_batch import TrialMetrics
        names = ("soft_pouch_yellow", "soft_pouch_yellow_fill")
        snapshot = {"deformables": [{"name": name, "model": 0, "tetrahedra": []}
                                    for name in names]}

        def check(*, displacement=0., bulge=0., speed=0., shape_change=0.):
            metrics = TrialMetrics(snapshot)
            for time in (1., 2., 8.):
                q = np.array([[-.1, -.1, .56], [.1, .1, .63]])
                velocity = np.zeros_like(q)
                if time == 8.:
                    q[:, 0] += displacement
                    q[1, 2] += bulge
                    velocity[1, 2] = speed
                    q[0, 0] += shape_change
                    q[1, 0] -= shape_change
                bodies = {name: {"positions": q, "velocities": velocity} for name in names}
                metrics.update({"deformables": bodies, "time": time, "soft_contact_count": 0,
                                "peak_soft_penetration": 0., "max_soft_penetration": 0.,
                                "minimum_tet_volume_ratio": 1.}, "settle_after_release")
            return metrics.report()["acceptance"]["unattended_parcel_stability"]

        self.assertTrue(check())
        self.assertFalse(check(displacement=.01))
        self.assertFalse(check(bulge=.01))
        self.assertFalse(check(speed=.1))
        self.assertFalse(check(shape_change=.01))

    def test_newton_recovery_rejects_launch_and_local_jitter(self):
        from conveyor_newton_batch import TrialMetrics
        # Six upper-film points under the press pads, plus a lower layer.
        upper = np.array([(x, -.375, .64) for x in (.025, .070, .115, .205, .250, .295)])
        vertices = np.concatenate((upper - (0., 0., .08), upper))
        snapshot = {"deformables": [{"name": "soft_mailer_blue", "model": 1,
                    "vertices": vertices, "triangles": [], "tetrahedra": [],
                    "transform": {"matrix": np.eye(4)}}]}

        def report(*, drift=0., jitter=0., slip=False):
            metrics = TrialMetrics(snapshot)
            # This fixture measures the same explicit top vertices at each phase.
            metrics.press_region["soft_mailer_blue"] = np.arange(12) >= 6
            for phase, time, height in (("settle_and_carton_drop", .6, .08),
                                        ("press_hold", 2.4, .065), ("recover", 3.5, .08)):
                q = vertices.copy()
                q[6:, 2] = config.WORKTABLE_TOP_Z + height
                velocity = np.zeros_like(q)
                if phase == "recover":
                    q[:, 0] += drift
                    velocity[0, 2] = jitter
                bodies = {name: {"positions": q, "velocities": velocity}
                          for name in ("soft_mailer_blue", "soft_mailer_blue_fill")}
                metrics.update({"deformables": bodies, "time": time, "soft_contact_count": 0,
                                "peak_soft_penetration": 0., "max_soft_penetration": 0.,
                                "minimum_tet_volume_ratio": 1.}, phase)
            for time in (6., 7.2, 7.5):
                q = vertices + (0., 0., 0. if slip and time == 7.5 else .3)
                bodies = {name: {"positions": q, "velocities": np.zeros_like(q)}
                          for name in ("soft_mailer_blue", "soft_mailer_blue_fill")}
                metrics.update({"deformables": bodies, "time": time, "soft_contact_count": 0,
                                "peak_soft_penetration": 0., "max_soft_penetration": 0.,
                                "minimum_tet_volume_ratio": 1.}, "hold")
            return metrics.report()

        stable = report()
        self.assertTrue(stable["acceptance"]["press_compression"])
        self.assertTrue(stable["acceptance"]["height_recovery"])
        self.assertTrue(stable["acceptance"]["settled_recovery"])
        self.assertTrue(stable["acceptance"]["lift_and_hold"])
        slipped = report(slip=True)
        self.assertGreater(slipped["lift_hold_seconds"], 1.)
        self.assertFalse(slipped["acceptance"]["lift_and_hold"])
        for failed in (report(drift=.15), report(jitter=2.)):
            self.assertTrue(failed["acceptance"]["height_recovery"])
            self.assertFalse(failed["acceptance"]["settled_recovery"])

    def test_removed_superdex_backend_is_rejected(self):
        with self.assertRaises(SystemExit):
            batch._parser().parse_args(["--backend", "superdex"])
        with self.assertRaisesRegex(ValueError, "only 'newton' is supported"):
            batch.run(SimpleNamespace(backend="superdex"))
        script = play.Script()
        with patch.dict("os.environ", {"GOBOT_CONVEYOR_BACKEND": "superdex"}):
            with self.assertRaisesRegex(ValueError, "only 'newton' is supported"):
                script._ready()


if __name__ == "__main__":
    unittest.main()
