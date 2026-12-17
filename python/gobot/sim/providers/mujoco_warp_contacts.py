"""MuJoCo Warp SDK contact export for the engine's typed physics snapshots.

This adapter owns device buffers and copies the solver's completed contact
pairs. Sign conventions, per-body forces and all visualization belong to C++.
"""
from __future__ import annotations

import numpy as np


def _filter_contact_pairs(worldid, geom, pos, normal, wrench, dist, efc_address):
    """Filter solved MuJoCo Warp contact arrays into validated [N, 16] pairs."""
    geom_arr = np.asarray(geom)
    efc_arr = np.asarray(efc_address)
    normal_arr = np.asarray(normal, dtype=np.float64).copy()
    wrench_arr = np.asarray(wrench, dtype=np.float64)
    active = efc_arr[:, 0] >= 0
    active &= (geom_arr >= 0).all(axis=1)

    # MuJoCo Warp heightfield/CCD narrowphase can emit grazing degenerate
    # contacts with an all-zero frame and zero solved wrench; skip only those
    # finite zero-wrench entries while preserving non-finite or non-zero-wrench
    # anomalies so native validation still catches genuine solver corruption.
    normal_finite = np.all(np.isfinite(normal_arr), axis=1)
    wrench_finite = np.all(np.isfinite(wrench_arr), axis=1)
    normal_norm = np.where(normal_finite, np.linalg.norm(normal_arr, axis=1), np.nan)
    wrench_norm = np.where(wrench_finite, np.linalg.norm(wrench_arr, axis=1), np.nan)
    degenerate_zero = normal_finite & wrench_finite & (normal_norm <= 1e-6) & (wrench_norm <= 1e-12)
    active &= ~degenerate_zero

    near_unit = active & normal_finite & (np.abs(normal_norm - 1.0) < 1e-2)
    if np.any(near_unit):
        normal_arr[near_unit] /= normal_norm[near_unit, None]

    return np.column_stack((
        worldid, geom_arr, pos, normal_arr, wrench_arr, dist,
    ))[active].astype(np.float64, copy=False)


class MuJoCoWarpContactSource:
    def __init__(self, model, wp_model, wp_data, *, bodies, sample_dt, device):
        import warp as wp

        self.model, self.wp_model, self.wp_data = model, wp_model, wp_data
        self.sample_dt, self.device = float(sample_dt), device
        if not np.isfinite(self.sample_dt) or self.sample_dt <= 0:
            raise ValueError("contact sample timestep must be positive")
        self.capacity = wp_data.naconmax
        self.geometries = []
        for index in range(model.ngeom):
            body = model.body(int(model.geom_bodyid[index])).name
            robot, link = bodies.get(body, ("", body))
            self.geometries.append((robot, link, model.geom(index).name))
        with wp.ScopedDevice(device):
            self.ids = wp.array(np.arange(self.capacity, dtype=np.int32), dtype=wp.int32)
            self.force = wp.zeros(self.capacity, dtype=wp.spatial_vector)
        self.clear()

    def clear(self, environments=None):
        if environments is None:
            self.pairs = np.empty((0, 16), dtype=np.float64)
        else:
            self.pairs = self.pairs[~np.isin(self.pairs[:, 0], environments)]

    def capture(self):
        """Call after a physics substep, before any forward/reset overwrites it."""
        import warp as wp
        import mujoco_warp as mjw

        data = self.wp_data
        with wp.ScopedDevice(self.device):
            count = int(data.nacon.numpy()[0])
            if count < 0 or count > self.capacity:
                raise OverflowError("MuJoCo Warp contact capacity exceeded")
            if count == 0:
                self.clear()
                return
            # SDK returns force:torque in N and N.m, on geom B, in world frame.
            self.force.zero_()
            mjw.contact_force(self.wp_model, data, self.ids, True, self.force)
            self.pairs = _filter_contact_pairs(
                data.contact.worldid.numpy()[:count],
                data.contact.geom.numpy()[:count],
                data.contact.pos.numpy()[:count],
                data.contact.frame.numpy()[:count, 0, :],
                self.force.numpy()[:count],
                data.contact.dist.numpy()[:count],
                data.contact.efc_address.numpy()[:count],
            )

    def snapshot(self, environments):
        # Selection and strict validation are performed by the native channel.
        return dict(geometries=self.geometries, pairs=self.pairs, sample_dt=self.sample_dt)
