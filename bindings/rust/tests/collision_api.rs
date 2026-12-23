//! Integration tests for Gobot M1.4 real-time Coal collision Rust SDK (C ABI v1.2).

use std::sync::Arc;
use std::thread;

use gobot::{
    broad_phase_batch, broad_phase_lower_bound, transform_aabbs, AabbSlot, BroadPhaseResult,
    BroadPhaseWorkspace, CollisionBatchQuery, CollisionDistanceOutcome, CollisionDistanceSlot,
    CollisionPairIndex, CollisionQueryOptions, CollisionShape, CollisionShapeKind,
    CollisionShapeRef, CollisionSolver, CollisionSolverConfig, ControlSdk, Status, Transform3,
};

fn rot_xyz(rx: f64, ry: f64, rz: f64) -> [f64; 9] {
    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();
    [
        cz * cy,
        cz * sy * sx - sz * cx,
        cz * sy * cx + sz * sx,
        sz * cy,
        sz * sy * sx + cz * cx,
        sz * sy * cx - cz * sx,
        -sy,
        cy * sx,
        cy * cx,
    ]
}

fn fibonacci_sphere_vertices(count: usize, radius: f64) -> Vec<[f64; 3]> {
    let golden = core::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    (0..count)
        .map(|i| {
            let y = 1.0 - (2.0 * i as f64 + 1.0) / count as f64;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let th = golden * i as f64;
            [radius * th.cos() * r, radius * y, radius * th.sin() * r]
        })
        .collect()
}

#[test]
fn all_7_shape_kinds_symmetry_finite_diff_and_halfspace_rejection() {
    let sdk = ControlSdk::connect().expect("connect");
    let mut solver = sdk.create_collision_solver().expect("solver");
    let cfg = solver.config().expect("config");
    assert_eq!(cfg, CollisionSolverConfig::default());

    let cloud = fibonacci_sphere_vertices(64, 0.07);
    let shapes: [(CollisionShapeKind, CollisionShape, Transform3); 7] = [
        (
            CollisionShapeKind::Sphere,
            sdk.create_sphere(0.06).unwrap(),
            Transform3::from_pos_rot_row_major([0.10, -0.15, 0.45], rot_xyz(0.1, 0.2, 0.3)),
        ),
        (
            CollisionShapeKind::Capsule,
            sdk.create_capsule(0.04, 0.14).unwrap(),
            Transform3::from_pos_rot_row_major([0.12, -0.18, 0.48], rot_xyz(0.4, -0.3, 0.5)),
        ),
        (
            CollisionShapeKind::Box,
            sdk.create_box([0.09, 0.06, 0.11]).unwrap(),
            Transform3::from_pos_rot_row_major([0.08, -0.22, 0.42], rot_xyz(0.35, -0.42, 0.55)),
        ),
        (
            CollisionShapeKind::Cylinder,
            sdk.create_cylinder(0.055, 0.12).unwrap(),
            Transform3::from_pos_rot_row_major([0.11, -0.16, 0.46], rot_xyz(-0.35, 0.45, -0.25)),
        ),
        (
            CollisionShapeKind::Ellipsoid,
            sdk.create_ellipsoid([0.08, 0.05, 0.10]).unwrap(),
            Transform3::from_pos_rot_row_major([0.09, -0.19, 0.44], rot_xyz(0.25, -0.5, 0.15)),
        ),
        (
            CollisionShapeKind::Halfspace,
            sdk.create_halfspace([0.0, 0.0, 2.0], 0.0).unwrap(),
            Transform3::from_pos_rot_row_major([0.0, 0.0, 0.0], rot_xyz(0.05, -0.04, 0.0)),
        ),
        (
            CollisionShapeKind::Convex,
            sdk.create_convex_points(&cloud, 0.005).unwrap(),
            Transform3::from_pos_rot_row_major([0.13, -0.14, 0.47], rot_xyz(-0.2, 0.3, 0.4)),
        ),
    ];

    for (expected_kind, s, _) in &shapes {
        assert_eq!(s.kind().unwrap(), *expected_kind);
    }
    assert_eq!(shapes[6].1.convex_vertex_count().unwrap(), 64);
    assert!(shapes[5].1.local_bounds().unwrap().is_none());
    assert!(shapes[5]
        .1
        .transformed_halfspace(&Transform3::IDENTITY)
        .unwrap()
        .is_some());

    for (i, (_, sa, tfa)) in shapes.iter().enumerate() {
        for (j, (_, sb, tfb0)) in shapes.iter().enumerate() {
            let mut pos_b = tfb0.position();
            if j != 5 {
                pos_b[0] += 0.42;
                pos_b[1] += 0.17;
                pos_b[2] += 0.09;
            }
            let tfb = Transform3::from_pos_rot_row_major(pos_b, tfb0.rot_row_major());

            let res_ab = solver.distance(sa, tfa, sb, &tfb);
            if i == 5 && j == 5 {
                assert_eq!(res_ab.unwrap_err().status(), Status::Unsupported);
                continue;
            }
            let CollisionDistanceOutcome::Certified(c_ab) = res_ab.unwrap() else {
                panic!("expected Certified for ({i}, {j})");
            };
            assert!(!c_ab.penetrating && c_ab.distance_m > 0.05);

            let CollisionDistanceOutcome::Certified(c_ba) =
                solver.distance(sb, &tfb, sa, tfa).unwrap()
            else {
                panic!("expected Certified swapped for ({j}, {i})");
            };
            assert!((c_ab.distance_m - c_ba.distance_m).abs() < 1e-5);
            let ndot = c_ab.normal_a_to_b[0] * c_ba.normal_a_to_b[0]
                + c_ab.normal_a_to_b[1] * c_ba.normal_a_to_b[1]
                + c_ab.normal_a_to_b[2] * c_ba.normal_a_to_b[2];
            assert!(ndot < -0.999);
        }
    }
}

#[test]
fn so3_rotation_contract_rejects_reflection_scaling_shear_zero_and_non_finite() {
    let mut solver = CollisionSolver::new().unwrap();
    let sph = CollisionShape::sphere(0.05).unwrap();
    let box_s = CollisionShape::box_half_extents([0.1, 0.1, 0.1]).unwrap();
    let good = Transform3::from_pos_rot_row_major([0.4, 0.0, 0.0], rot_xyz(0.2, -0.3, 0.4));

    let bad_cases = [
        (
            "NaN",
            Transform3::from_pos_rot_row_major(
                [0.0; 3],
                [f64::NAN, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            ),
            Status::NonFinite,
        ),
        (
            "reflection",
            Transform3::from_pos_rot_row_major(
                [0.0; 3],
                [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            ),
            Status::InvalidArgument,
        ),
        (
            "scaling",
            Transform3::from_pos_rot_row_major(
                [0.0; 3],
                [1.001, 0.0, 0.0, 0.0, 1.001, 0.0, 0.0, 0.0, 1.001],
            ),
            Status::InvalidArgument,
        ),
        (
            "shear",
            Transform3::from_pos_rot_row_major(
                [0.0; 3],
                [1.0, 1e-3, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            ),
            Status::InvalidArgument,
        ),
        (
            "zero",
            Transform3::from_pos_rot_row_major([0.0; 3], [0.0; 9]),
            Status::InvalidArgument,
        ),
    ];

    for (label, bad_tf, expected) in bad_cases {
        assert_eq!(
            solver
                .distance(&sph, &bad_tf, &box_s, &good)
                .unwrap_err()
                .status(),
            expected,
            "distance {label}"
        );
        assert_eq!(
            box_s.transformed_aabb(&bad_tf).unwrap_err().status(),
            expected,
            "transformed_aabb {label}"
        );
        assert_eq!(
            broad_phase_lower_bound(&sph, &bad_tf, &box_s, &good)
                .unwrap_err()
                .status(),
            expected,
            "broad_phase {label}"
        );
        assert_eq!(
            box_s
                .prepare_witness_context(&bad_tf, [0.0, 0.0, -1.0], [0.0; 3])
                .unwrap_err()
                .status(),
            expected,
            "prepare_witness_context {label}"
        );
    }

    // Zero normal (e.g. from a conservative stop) must never be accepted by witness context.
    assert_eq!(
        box_s
            .prepare_witness_context(&Transform3::IDENTITY, [0.0, 0.0, 0.0], [0.0; 3])
            .unwrap_err()
            .status(),
        Status::InvalidArgument
    );
}

#[test]
fn collinear_reproducer_batch_helpers_and_witness_overhang_slopes() {
    let mut solver = CollisionSolver::new().unwrap();

    // 1. Collinear-simplex degeneracy reproducer (157.833 mm separated).
    let cap = CollisionShape::capsule(0.03, 0.35).unwrap();
    let cyl = CollisionShape::cylinder(0.028, 0.05).unwrap();
    let tfa = Transform3::from_pos_rot_row_major(
        [0.3, 0.0, 0.37999999999999995],
        [
            1.0,
            0.0,
            0.0,
            0.0,
            2.220446049250313e-16,
            -1.0,
            0.0,
            1.0,
            2.220446049250313e-16,
        ],
    );
    let tfb = Transform3::from_pos_rot_row_major(
        [0.13835336888480798, 0.32712991810177683, 0.5604302522034967],
        [
            0.699931298882971,
            0.17763673550142559,
            -0.6917668444240399,
            -0.4101056101141519,
            0.892943233412283,
            -0.18564959050888447,
            0.5847303356222393,
            0.4136394228112376,
            0.6978487389825175,
        ],
    );
    let CollisionDistanceOutcome::Certified(c) = solver.distance(&cap, &tfa, &cyl, &tfb).unwrap()
    else {
        panic!("collinear reproducer must recover Certified separation");
    };
    assert!(!c.penetrating && (c.distance_m - 0.1578332664).abs() < 1e-5);

    // 2. Batch AABB, broad-phase, and distance (including BEYOND_BOUND & hint ray) match single.
    let box_400 = CollisionShape::box_half_extents([0.20, 0.05, 0.02]).unwrap();
    let table = CollisionShape::halfspace([0.0, 0.0, 1.0], 0.0).unwrap();
    let shapes: [CollisionShapeRef<'_>; 4] = [
        cap.as_shape_ref(),
        cyl.as_shape_ref(),
        box_400.as_shape_ref(),
        table.as_shape_ref(),
    ];
    let tilt = -0.005_f64;
    let tf_box = Transform3::from_pos_rot_row_major(
        [
            0.0,
            0.0,
            0.020 + 0.02 * tilt.cos() + 0.20 * tilt.abs().sin(),
        ],
        rot_xyz(0.0, tilt, 0.0),
    );
    let tfs = [tfa, tfb, tf_box, Transform3::IDENTITY];

    let mut aabbs = [AabbSlot::default(); 4];
    transform_aabbs(&shapes, &tfs, &mut aabbs).unwrap();
    assert!(aabbs[0].get().is_some());
    assert!(aabbs[3].get().is_none());
    assert_eq!(aabbs[2].get(), box_400.transformed_aabb(&tf_box).unwrap());

    let pairs = [
        CollisionPairIndex::new(0, 1),
        CollisionPairIndex::new(2, 3),
        CollisionPairIndex::new(3, 3),
    ];
    let mut bp = [BroadPhaseResult::default(); 3];
    broad_phase_batch(&shapes, &tfs, &pairs, &mut bp).unwrap();
    assert_eq!(
        bp[0].lower_bound_m(),
        broad_phase_lower_bound(&cap, &tfa, &cyl, &tfb).unwrap()
    );
    assert!(bp[1].lower_bound_m().unwrap() <= 0.020 + 1e-6);
    assert!(bp[2].lower_bound_m().is_none());

    let bq = [
        CollisionBatchQuery::new(0, 1).with_upper_bound(0.05),
        CollisionBatchQuery::new(2, 3),
    ];
    let mut bres = [CollisionDistanceSlot::default(); 2];
    solver
        .distance_batch(&shapes, &tfs, &bq, &mut bres)
        .unwrap();
    match bres[0].outcome() {
        CollisionDistanceOutcome::BeyondBound { lower_bound_m, .. } => {
            assert!(lower_bound_m >= 0.05 - 1e-6);
        }
        other => panic!("expected BeyondBound, got {other:?}"),
    }
    let CollisionDistanceOutcome::Certified(d_box) = bres[1].outcome() else {
        panic!("expected Certified for tilted box vs table");
    };
    assert!((d_box.distance_m - 0.020).abs() < 1e-4);

    // Hint ray warm-start round-trip.
    let opt = CollisionQueryOptions {
        distance_upper_bound: Some(0.05),
        hint_ray_a: Some([1.0, 0.0, 0.0]),
    };
    let CollisionDistanceOutcome::BeyondBound {
        updated_hint_ray_a, ..
    } = solver
        .distance_with_options(&cap, &tfa, &cyl, &tfb, &opt)
        .unwrap()
    else {
        panic!("expected BeyondBound with hint");
    };
    assert!(updated_hint_ray_a.is_some());

    // 3. Witness overhang slopes single & batch parity (15 DOFs).
    let ctx = box_400
        .prepare_witness_context(&tf_box, d_box.normal_a_to_b, d_box.point_a)
        .unwrap();
    assert!(ctx.witness_support_slack_m() < 1e-6);
    let (sp, sn) = box_400
        .witness_overhang_slopes(&ctx, &tf_box, [1.0, 0.0, 0.0], 0.20)
        .unwrap();
    assert!((sp - 0.39).abs() < 0.015 && sn < 1e-3);

    let tangents: [[f64; 3]; 15] = core::array::from_fn(|j| {
        [
            (0.3 * j as f64).cos(),
            (0.5 * j as f64).sin(),
            if j % 3 == 0 { 0.0 } else { 0.25 },
        ]
    });
    let caps: [f64; 15] = core::array::from_fn(|j| 0.05 + 0.02 * j as f64);
    let mut b_sp = [0.0; 15];
    let mut b_sn = [0.0; 15];
    box_400
        .witness_slopes_batch(&ctx, &tf_box, &tangents, &caps, &mut b_sp, &mut b_sn)
        .unwrap();
    for j in 0..15 {
        let (s1, s2) = box_400
            .witness_overhang_slopes(&ctx, &tf_box, tangents[j], caps[j])
            .unwrap();
        assert_eq!(b_sp[j], s1);
        assert_eq!(b_sn[j], s2);
    }

    assert_eq!(
        table
            .prepare_witness_context(&Transform3::IDENTITY, [0.0, 0.0, 1.0], [0.0; 3])
            .unwrap_err()
            .status(),
        Status::Unsupported
    );
}

#[test]
fn cross_thread_send_sync_and_executing_thread_fp_guard() {
    let sdk = ControlSdk::connect().expect("connect");
    let shape_a = Arc::new(sdk.create_box([0.08, 0.08, 0.08]).unwrap());
    let shape_b = Arc::new(sdk.create_cylinder(0.05, 0.10).unwrap());
    let mut solver = sdk.create_collision_solver().unwrap();

    let sa = Arc::clone(&shape_a);
    let sb = Arc::clone(&shape_b);
    let handle = thread::spawn(move || {
        let tf_a = Transform3::IDENTITY;
        let tf_b = Transform3::from_pos_rot_row_major([0.25, 0.0, 0.0], rot_xyz(0.2, 0.3, 0.4));

        // Corrupt executing-thread rounding mode via fesetround (x86_64/Linux/Unix).
        #[cfg(target_os = "linux")]
        {
            extern "C" {
                fn fegetround() -> i32;
                fn fesetround(round: i32) -> i32;
            }
            const FE_UPWARD: i32 = 0x0800;
            let orig = unsafe { fegetround() };
            assert_eq!(unsafe { fesetround(FE_UPWARD) }, 0);
            let err = solver
                .distance(&sa, &tf_a, &sb, &tf_b)
                .expect_err("poisoned worker rounding must be rejected");
            assert_eq!(unsafe { fesetround(orig) }, 0);
            assert_eq!(err.status(), Status::FpEnvError);
        }

        let CollisionDistanceOutcome::Certified(c) =
            solver.distance(&sa, &tf_a, &sb, &tf_b).unwrap()
        else {
            panic!("worker clean distance must succeed");
        };
        assert!(!c.penetrating && c.distance_m > 0.05);
    });
    handle.join().expect("worker joined");
}

#[test]
fn cylinder_rotated_aabb_near_axis_and_random_enclosure() {
    let sdk = ControlSdk::connect().expect("connect");
    let cyl = sdk.create_cylinder(0.1, 0.2).unwrap();

    let assert_encloses = |tf: &Transform3, rad: f64, hlen: f64| {
        let aabb = cyl.transformed_aabb(tf).unwrap().expect("bounded cylinder");
        let r = tf.rot_row_major();
        let p = tf.position();
        for axis in 0..3 {
            let r0 = r[axis * 3];
            let r1 = r[axis * 3 + 1];
            let theta = if r0 == 0.0 && r1 == 0.0 {
                0.0
            } else {
                r1.atan2(r0)
            };
            let (s, c) = theta.sin_cos();
            let mut max_w = f64::NEG_INFINITY;
            let mut min_w = f64::INFINITY;
            for sign_r in [1.0, -1.0] {
                for sign_z in [1.0, -1.0] {
                    let lx = sign_r * rad * c;
                    let ly = sign_r * rad * s;
                    let lz = sign_z * hlen;
                    let w =
                        p[axis] + r[axis * 3] * lx + r[axis * 3 + 1] * ly + r[axis * 3 + 2] * lz;
                    max_w = max_w.max(w);
                    min_w = min_w.min(w);
                }
            }
            assert!(
                aabb.max[axis] >= max_w && aabb.max[axis] - max_w < 1e-11,
                "axis {axis} max underestimate or loose: aabb={} exact={max_w}",
                aabb.max[axis]
            );
            assert!(
                aabb.min[axis] <= min_w && min_w - aabb.min[axis] < 1e-11,
                "axis {axis} min underestimate or loose: aabb={} exact={min_w}",
                aabb.min[axis]
            );
        }
    };

    // Exact P1 reproducer: r=0.1, half_len=0.2, rotY=1e-8 rad.
    let tf_repro = Transform3::from_pos_rot_row_major([0.0; 3], rot_xyz(0.0, 1e-8, 0.0));
    assert_encloses(&tf_repro, 0.1, 0.2);

    // Near-axis rotations around X, Y, Z including pi/2 and pi offsets.
    let angles = [
        0.0,
        1e-12,
        -1e-10,
        1e-8,
        -1e-8,
        1e-6,
        1e-4,
        core::f64::consts::FRAC_PI_2,
        core::f64::consts::FRAC_PI_2 + 1e-8,
        core::f64::consts::PI - 1e-8,
    ];
    for &ang in &angles {
        assert_encloses(
            &Transform3::from_pos_rot_row_major([0.1, -0.2, 0.3], rot_xyz(ang, 0.0, 0.0)),
            0.1,
            0.2,
        );
        assert_encloses(
            &Transform3::from_pos_rot_row_major([0.1, -0.2, 0.3], rot_xyz(0.0, ang, 0.0)),
            0.1,
            0.2,
        );
        assert_encloses(
            &Transform3::from_pos_rot_row_major([0.1, -0.2, 0.3], rot_xyz(0.0, 0.0, ang)),
            0.1,
            0.2,
        );
    }

    // Batch parity & 64 deterministic pseudo-random SO(3) poses.
    let mut state: u64 = 0xC11D_E900_A5A5_1234;
    let mut next_u = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) * (1.0 / 9007199254740992.0) * 2.0 - 1.0
    };
    let mut tfs = Vec::with_capacity(64);
    for _ in 0..64 {
        let tf = Transform3::from_pos_rot_row_major(
            [2.0 * next_u(), 2.0 * next_u(), 2.0 * next_u()],
            rot_xyz(
                core::f64::consts::PI * next_u(),
                core::f64::consts::PI * next_u(),
                core::f64::consts::PI * next_u(),
            ),
        );
        assert_encloses(&tf, 0.1, 0.2);
        tfs.push(tf);
    }
    let refs = vec![cyl.as_shape_ref(); tfs.len()];
    let mut batch_slots = vec![AabbSlot::default(); tfs.len()];
    transform_aabbs(&refs, &tfs, &mut batch_slots).unwrap();
    for (tf, slot) in tfs.iter().zip(batch_slots.iter()) {
        assert_eq!(slot.get(), cyl.transformed_aabb(tf).unwrap());
    }
}

#[test]
fn box_support_is_process_order_deterministic_after_axis_aligned_query() {
    let sdk = ControlSdk::connect().expect("connect");
    let mut solver = sdk.create_collision_solver().expect("solver");

    // First execute an axis-aligned Box-Box query (dir.y == 0 && dir.z == 0).
    // Upstream Coal 3.0.4 had a `static const inflate` bug in `getShapeSupport(Box)`
    // that permanently latched `1 + 1e-10` on this first call for the rest of the process!
    let b1 = sdk.create_box([0.1, 0.1, 0.1]).unwrap();
    let b2 = sdk.create_box([0.1, 0.1, 0.1]).unwrap();
    let t_id = Transform3::IDENTITY;
    let t_x = Transform3::from_pos_rot_row_major([0.5, 0.0, 0.0], Transform3::IDENTITY.rot_row_major());
    let _ = solver.distance(&b1, &t_id, &b2, &t_x).unwrap();

    // Now evaluate a slightly tilted Box (0.21x0.21x0.18) vs Cylinder (r=0.027, hl=0.042)
    // where no coordinate of `dir` is identically zero. The witness point on the Box MUST stay
    // deterministic regardless of prior axis-aligned Box queries in the same process.
    let box_shape = sdk.create_box([0.21, 0.21, 0.18]).unwrap();
    let stem = sdk.create_cylinder(0.027, 0.042).unwrap();
    let pa = [1.4000393553403645, -1.2985872440808452e-5, 1.0199862362839605];
    let ra = [
        0.9999999953464088,
        9.647373892536703e-5,
        -1.051959502150242e-11,
        -9.647373892536703e-5,
        0.9999999953464088,
        8.535611650319111e-13,
        1.0519677318785516e-11,
        -8.525462963960814e-13,
        1.0,
    ];
    let pb = [0.9390634324903973, -0.1398490998843438, 0.969027455204994];
    let rb = [
        0.23382126084806948,
        0.027724731536562016,
        -0.9718842303673029,
        -0.9571380313632649,
        -0.16916023442833902,
        -0.23509913654925002,
        -0.17092222469144436,
        0.9851985354990003,
        -0.01301686433640925,
    ];
    let tfa = Transform3::from_pos_rot_row_major(pa, ra);
    let tfb = Transform3::from_pos_rot_row_major(pb, rb);
    let out_before = match solver.distance(&box_shape, &tfa, &stem, &tfb).unwrap() {
        CollisionDistanceOutcome::Certified(c) => c,
        other => panic!("expected Certified, got {other:?}"),
    };
    // Re-run an axis-aligned Box-Box query and re-evaluate the tilted query:
    // outputs must remain bit-for-bit identical and match consistent constant inflation.
    let _ = solver.distance(&b1, &t_id, &b2, &t_x).unwrap();
    let out_after = match solver.distance(&box_shape, &tfa, &stem, &tfb).unwrap() {
        CollisionDistanceOutcome::Certified(c) => c,
        other => panic!("expected Certified, got {other:?}"),
    };
    assert_eq!(out_before.distance_m.to_bits(), out_after.distance_m.to_bits());
    assert_eq!(out_before.point_a, out_after.point_a);
    assert_eq!(out_before.point_b, out_after.point_b);
    assert_eq!(out_before.normal_a_to_b, out_after.normal_a_to_b);
    // Witness must sit consistently on the box face with sub-nanometer normal precision.
    let dx = out_after.point_a[0] - pa[0];
    let dy = out_after.point_a[1] - pa[1];
    let dz = out_after.point_a[2] - pa[2];
    let x_loc = ra[0] * dx + ra[3] * dy + ra[6] * dz;
    assert!(
        (x_loc + 0.21 * (1.0 + 1e-10)).abs() < 1e-14,
        "Box local witness x_loc must be deterministically consistent: x_loc={x_loc:.17e}"
    );
}

fn format_target_box_query_fingerprint(sdk: &ControlSdk, solver: &mut CollisionSolver) -> String {
    let box_shape = sdk.create_box([0.21, 0.21, 0.18]).unwrap();
    let stem = sdk.create_cylinder(0.027, 0.042).unwrap();
    let pa = [1.4000393553403645, -1.2985872440808452e-5, 1.0199862362839605];
    let ra = [
        0.9999999953464088,
        9.647373892536703e-5,
        -1.051959502150242e-11,
        -9.647373892536703e-5,
        0.9999999953464088,
        8.535611650319111e-13,
        1.0519677318785516e-11,
        -8.525462963960814e-13,
        1.0,
    ];
    let pb = [0.9390634324903973, -0.1398490998843438, 0.969027455204994];
    let rb = [
        0.23382126084806948,
        0.027724731536562016,
        -0.9718842303673029,
        -0.9571380313632649,
        -0.16916023442833902,
        -0.23509913654925002,
        -0.17092222469144436,
        0.9851985354990003,
        -0.01301686433640925,
    ];
    let tfa = Transform3::from_pos_rot_row_major(pa, ra);
    let tfb = Transform3::from_pos_rot_row_major(pb, rb);
    let c = match solver.distance(&box_shape, &tfa, &stem, &tfb).unwrap() {
        CollisionDistanceOutcome::Certified(c) => c,
        other => panic!("expected Certified, got {other:?}"),
    };
    let n_ba = [
        -c.normal_a_to_b[0],
        -c.normal_a_to_b[1],
        -c.normal_a_to_b[2],
    ];
    let ctx_a = box_shape
        .prepare_witness_context(&tfa, c.normal_a_to_b, c.point_a)
        .unwrap();
    let ctx_b = stem
        .prepare_witness_context(&tfb, n_ba, c.point_b)
        .unwrap();
    assert!(ctx_a.witness_support_slack_m() <= 1e-12);
    assert!(ctx_b.witness_support_slack_m() <= 1e-12);

    let tangents = [
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.7071067811865475, 0.7071067811865475],
        [0.3, -0.5, 0.8],
    ];
    let caps = [0.02, 0.05, 0.12, 0.25];
    let mut lines = format!(
        "BOX_DET_FP|{:016x}|{:016x},{:016x},{:016x}|{:016x},{:016x},{:016x}|{:016x},{:016x},{:016x}|{:016x},{:016x}",
        c.distance_m.to_bits(),
        c.normal_a_to_b[0].to_bits(),
        c.normal_a_to_b[1].to_bits(),
        c.normal_a_to_b[2].to_bits(),
        c.point_a[0].to_bits(),
        c.point_a[1].to_bits(),
        c.point_a[2].to_bits(),
        c.point_b[0].to_bits(),
        c.point_b[1].to_bits(),
        c.point_b[2].to_bits(),
        ctx_a.witness_support_slack_m().to_bits(),
        ctx_b.witness_support_slack_m().to_bits(),
    );
    for (dir, cap) in tangents.iter().zip(caps.iter()) {
        let (spa, sna) = box_shape
            .witness_overhang_slopes(&ctx_a, &tfa, *dir, *cap)
            .unwrap();
        let (spb, snb) = stem
            .witness_overhang_slopes(&ctx_b, &tfb, *dir, *cap)
            .unwrap();
        lines.push_str(&format!(
            "|{:016x},{:016x},{:016x},{:016x}",
            spa.to_bits(),
            sna.to_bits(),
            spb.to_bits(),
            snb.to_bits(),
        ));
    }
    lines
}

#[test]
#[ignore]
fn box_determinism_child_worker() {
    let mode = std::env::var("GOBOT_BOX_DET_MODE").expect("GOBOT_BOX_DET_MODE env var");
    let sdk = ControlSdk::connect().expect("connect");
    let mut solver = sdk.create_collision_solver().expect("solver");
    let b1 = sdk.create_box([0.1, 0.1, 0.1]).unwrap();
    let b2 = sdk.create_box([0.1, 0.1, 0.1]).unwrap();
    let t_id = Transform3::IDENTITY;
    let t_x = Transform3::from_pos_rot_row_major([0.5, 0.0, 0.0], Transform3::IDENTITY.rot_row_major());

    let fp = match mode.as_str() {
        "A" => {
            let _ = solver.distance(&b1, &t_id, &b2, &t_x).unwrap();
            format_target_box_query_fingerprint(&sdk, &mut solver)
        }
        "B" => {
            let first = format_target_box_query_fingerprint(&sdk, &mut solver);
            let _ = solver.distance(&b1, &t_id, &b2, &t_x).unwrap();
            let after = format_target_box_query_fingerprint(&sdk, &mut solver);
            assert_eq!(first, after, "Process B diverged before vs after axis-aligned query");
            after
        }
        "C" => format_target_box_query_fingerprint(&sdk, &mut solver),
        other => panic!("unexpected GOBOT_BOX_DET_MODE={other}"),
    };
    println!("{fp}");
}

#[test]
fn box_support_multi_process_order_determinism() {
    let exe = std::env::current_exe().expect("current_exe");
    let run_child = |mode: &str| -> String {
        let out = std::process::Command::new(&exe)
            .args(["--exact", "box_determinism_child_worker", "--ignored", "--nocapture"])
            .env("GOBOT_BOX_DET_MODE", mode)
            .output()
            .expect("spawn child process");
        assert!(
            out.status.success(),
            "child mode {mode} failed: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8(out.stdout).expect("utf8 stdout");
        stdout
            .lines()
            .find(|line| line.starts_with("BOX_DET_FP|"))
            .unwrap_or_else(|| panic!("missing BOX_DET_FP line in mode {mode}: {stdout}"))
            .to_string()
    };

    let fp_a = run_child("A"); // Process A: axis-aligned -> tilted
    let fp_b = run_child("B"); // Process B: tilted -> axis-aligned -> tilted
    let fp_c = run_child("C"); // Process C: direct tilted (first Box query in OS process)
    assert_eq!(fp_a, fp_c, "Process A (axis->tilted) vs Process C (direct tilted) diverged");
    assert_eq!(fp_b, fp_c, "Process B (tilted->axis->tilted) vs Process C (direct tilted) diverged");
}

#[test]
fn box_analytic_and_critical_contact_geometry_bounds() {
    let sdk = ControlSdk::connect().expect("connect");
    let mut solver = sdk.create_collision_solver().expect("solver");

    let h_a = [0.21, 0.17, 0.13];
    let h_b = [0.15, 0.11, 0.09];
    let box_a = sdk.create_box(h_a).unwrap();
    let box_b = sdk.create_box(h_b).unwrap();
    let sphere = sdk.create_sphere(0.05).unwrap();
    let cyl = sdk.create_cylinder(0.05, 0.06).unwrap();
    let halfspace = sdk.create_halfspace([0.0, 0.0, 1.0], 0.0).unwrap();
    let id = Transform3::IDENTITY;
    let rot_id = id.rot_row_major();

    // Analytical Box-Sphere (all 6 signed faces) & Box-Halfspace (+Z exact vs -Z conservative inflate).
    let flip_x_rot = rot_xyz(core::f64::consts::PI, 0.0, 0.0);
    let expected_neg_z_inflate = 1e-10 * h_a[2];
    for gap in [0.28, 0.02, 1e-3, 1e-5, 1e-7, 0.0, -1e-5, -1e-3, -0.02] {
        for axis in 0..3usize {
            for sign in [1.0, -1.0] {
                let mut pos = [0.0; 3];
                pos[axis] = sign * (h_a[axis] + 0.05 + gap);
                let ts = Transform3::from_pos_rot_row_major(pos, rot_id);
                match solver.distance(&box_a, &id, &sphere, &ts).unwrap() {
                    CollisionDistanceOutcome::Certified(c) => {
                        assert!(
                            (c.distance_m - gap).abs() < 1e-11,
                            "box-sphere gap={gap} axis={axis} sign={sign} got={}",
                            c.distance_m
                        );
                    }
                    CollisionDistanceOutcome::ConservativeStop(_) if gap == 0.0 => {}
                    other => panic!("unexpected box-sphere outcome for gap={gap}: {other:?}"),
                }
            }
        }
        let tb_neg = Transform3::from_pos_rot_row_major([0.0, 0.0, h_a[2] + gap], rot_id);
        let tb_pos = Transform3::from_pos_rot_row_major([0.0, 0.0, h_a[2] + gap], flip_x_rot);
        let rn = solver.distance(&box_a, &tb_neg, &halfspace, &id).unwrap();
        let rp = solver.distance(&box_a, &tb_pos, &halfspace, &id).unwrap();
        if gap == 0.0 {
            if let CollisionDistanceOutcome::Certified(cn) = rn {
                assert!(cn.distance_m <= 1e-12 && cn.distance_m.abs() <= expected_neg_z_inflate + 1e-12);
            }
            if let CollisionDistanceOutcome::Certified(cp) = rp {
                assert!(cp.distance_m.abs() <= 1e-12);
            }
        } else {
            let (
                CollisionDistanceOutcome::Certified(cn),
                CollisionDistanceOutcome::Certified(cp),
            ) = (rn, rp)
            else {
                panic!("unexpected box-halfspace outcome for gap={gap}");
            };
            assert!((cp.distance_m - gap).abs() < 1e-12);
            assert!((cn.distance_m - (gap - expected_neg_z_inflate)).abs() < 1e-12);
            assert!(cn.distance_m <= cp.distance_m);
        }
    }

    // GJK/EPA Box-Cylinder on +X vs -X faces: bounded conservative asymmetry (~1e-10 * hx).
    for gap in [0.28, 0.02, 1e-3, 1e-5, 1e-7, 0.0, -1e-5, -1e-3, -0.02] {
        let tc_pos = Transform3::from_pos_rot_row_major([h_a[0] + 0.05 + gap, 0.0, 0.0], rot_id);
        let tc_neg = Transform3::from_pos_rot_row_major([-(h_a[0] + 0.05 + gap), 0.0, 0.0], rot_id);
        let rp = solver.distance(&box_a, &id, &cyl, &tc_pos).unwrap();
        let rn = solver.distance(&box_a, &id, &cyl, &tc_neg).unwrap();
        if gap > 1e-6 {
            let (CollisionDistanceOutcome::Certified(cp), CollisionDistanceOutcome::Certified(cn)) =
                (rp, rn)
            else {
                panic!("expected Certified for separated box-cyl gap={gap}");
            };
            assert!((cp.distance_m - gap).abs() <= 1e-6);
            assert!((cn.distance_m - gap).abs() <= 1e-6);
            assert!(cn.distance_m <= cp.distance_m + 1e-12);
            assert!((cp.distance_m - cn.distance_m).abs() <= 1e-9);
            let ctx_p = box_a
                .prepare_witness_context(&id, cp.normal_a_to_b, cp.point_a)
                .unwrap();
            let ctx_n = box_a
                .prepare_witness_context(&id, cn.normal_a_to_b, cn.point_a)
                .unwrap();
            assert!(ctx_p.witness_support_slack_m() <= 1e-12);
            assert!(ctx_n.witness_support_slack_m() <= 1e-12);
        } else if gap >= 0.0 {
            for r in [rp, rn] {
                if let CollisionDistanceOutcome::Certified(c) = r {
                    assert!(c.distance_m <= 1e-5, "critical contact false clearance: {}", c.distance_m);
                }
            }
        } else {
            for r in [rp, rn] {
                let CollisionDistanceOutcome::Certified(c) = r else {
                    panic!("expected Certified penetration for gap={gap}");
                };
                assert!(c.penetrating && (c.distance_m - gap).abs() <= 1e-4);
            }
        }
    }

    // GJK/EPA Box-Box +/- faces & 45-degree rotated edge-to-face.
    for axis in 0..3usize {
        for gap in [0.02, 1e-3, 0.0, -1e-3, -0.03] {
            let mut p_pos = [0.0; 3];
            let mut p_neg = [0.0; 3];
            p_pos[axis] = h_a[axis] + h_b[axis] + gap;
            p_neg[axis] = -(h_a[axis] + h_b[axis] + gap);
            let rp = solver
                .distance(&box_a, &id, &box_b, &Transform3::from_pos_rot_row_major(p_pos, rot_id))
                .unwrap();
            let rn = solver
                .distance(&box_a, &id, &box_b, &Transform3::from_pos_rot_row_major(p_neg, rot_id))
                .unwrap();
            if gap > 0.0 {
                let (
                    CollisionDistanceOutcome::Certified(cp),
                    CollisionDistanceOutcome::Certified(cn),
                ) = (rp, rn)
                else {
                    panic!("expected Certified separated box-box gap={gap}");
                };
                assert!((cp.distance_m - gap).abs() <= 1e-6);
                assert!((cn.distance_m - gap).abs() <= 1e-6);
                assert!((cp.distance_m - cn.distance_m).abs() <= 1e-9);
            } else if gap == 0.0 {
                for r in [rp, rn] {
                    if let CollisionDistanceOutcome::Certified(c) = r {
                        assert!(c.distance_m <= 1e-6);
                    }
                }
            } else {
                for r in [rp, rn] {
                    let CollisionDistanceOutcome::Certified(c) = r else {
                        panic!("expected Certified penetrating box-box gap={gap}");
                    };
                    assert!(c.penetrating && (c.distance_m - gap).abs() <= 1e-4);
                }
            }
        }
    }

    let t_rot45 =
        Transform3::from_pos_rot_row_major([0.0, 0.0, 0.0], rot_xyz(0.0, 0.0, core::f64::consts::FRAC_PI_4));
    let diag_x = (h_a[0] + h_a[1]) * core::f64::consts::FRAC_1_SQRT_2;
    for gap in [0.02, 1e-4, -1e-3] {
        let tb = Transform3::from_pos_rot_row_major([diag_x + h_b[0] + gap, 0.0, 0.0], rot_id);
        let CollisionDistanceOutcome::Certified(c) =
            solver.distance(&box_a, &t_rot45, &box_b, &tb).unwrap()
        else {
            panic!("expected Certified rotated box-box gap={gap}");
        };
        let tol = if gap > 0.0 { 1e-6 } else { 1e-4 };
        assert!((c.distance_m - gap).abs() <= tol);
        if gap > 0.0 {
            let ctx = box_a
                .prepare_witness_context(&t_rot45, c.normal_a_to_b, c.point_a)
                .unwrap();
            assert!(ctx.witness_support_slack_m() <= 1e-12);
        }
    }
}

#[test]
fn broad_phase_workspace_parity_capacity_transactionality_and_large_n_shapes() {
    let sdk = ControlSdk::connect().expect("connect");

    // Capacity guards.
    assert_eq!(
        sdk.create_broad_phase_workspace(0).err().unwrap().status(),
        Status::InvalidArgument
    );
    assert_eq!(
        sdk.create_broad_phase_workspace(65_537)
            .err()
            .unwrap()
            .status(),
        Status::CapacityExceeded
    );

    // Build 300 mixed shapes (> fixed stack cache 256) including 2 Halfspaces.
    let cloud = fibonacci_sphere_vertices(32, 0.05);
    let mut shapes = Vec::with_capacity(300);
    let mut tfs = Vec::with_capacity(300);
    for i in 0..300usize {
        let sh = match i % 7 {
            0 => sdk.create_sphere(0.05 + 0.001 * (i % 10) as f64).unwrap(),
            1 => sdk.create_capsule(0.03, 0.08).unwrap(),
            2 => sdk.create_box([0.06, 0.08, 0.04]).unwrap(),
            3 => sdk.create_cylinder(0.04, 0.07).unwrap(),
            4 => sdk.create_ellipsoid([0.05, 0.04, 0.06]).unwrap(),
            5 => sdk.create_convex_points(&cloud, 0.005).unwrap(),
            _ => {
                if i < 14 {
                    sdk.create_halfspace([0.0, 0.0, 1.0], -0.05).unwrap()
                } else {
                    sdk.create_box([0.05, 0.05, 0.05]).unwrap()
                }
            }
        };
        let fi = i as f64;
        let tf = Transform3::from_pos_rot_row_major(
            [0.3 * (fi * 0.13).cos(), 0.3 * (fi * 0.17).sin(), 0.2 + 0.005 * fi],
            rot_xyz(0.1 * fi, -0.07 * fi, 0.05 * fi),
        );
        shapes.push(sh);
        tfs.push(tf);
    }
    let refs: Vec<CollisionShapeRef<'_>> = shapes.iter().map(|s| s.as_shape_ref()).collect();
    let mut pairs = Vec::new();
    for a in (0..300usize).step_by(5) {
        for b in (a + 1..300usize).step_by(7) {
            pairs.push(CollisionPairIndex::new(a as u32, b as u32));
        }
    }
    // Explicitly include Halfspace-Halfspace, Bounded-Halfspace, Halfspace-Bounded.
    pairs.push(CollisionPairIndex::new(6, 13));
    pairs.push(CollisionPairIndex::new(0, 6));
    pairs.push(CollisionPairIndex::new(6, 2));

    let mut ws = sdk.create_broad_phase_workspace(300).unwrap();
    assert_eq!(ws.capacity().unwrap(), 300);

    let mut out_ws = vec![BroadPhaseResult::default(); pairs.len()];
    let mut out_stateless = vec![BroadPhaseResult::default(); pairs.len()];
    ws.broad_phase_batch(&refs, &tfs, &pairs, &mut out_ws)
        .unwrap();
    broad_phase_batch(&refs, &tfs, &pairs, &mut out_stateless).unwrap();

    for (k, pair) in pairs.iter().enumerate() {
        let ia = pair.index_a() as usize;
        let ib = pair.index_b() as usize;
        let single = broad_phase_lower_bound(&shapes[ia], &tfs[ia], &shapes[ib], &tfs[ib]).unwrap();
        assert_eq!(
            out_ws[k].lower_bound_m(),
            single,
            "workspace mismatch at pair {k} ({ia},{ib})"
        );
        assert_eq!(
            out_stateless[k].lower_bound_m(),
            single,
            "stateless mismatch at pair {k} ({ia},{ib})"
        );
    }

    // Also verify stateless <= 256 fast path bit-exact parity.
    let sub_pairs: Vec<CollisionPairIndex> = (0..128u32)
        .map(|i| CollisionPairIndex::new(i, (i + 7) % 200))
        .collect();
    let mut sub_ws = vec![BroadPhaseResult::default(); sub_pairs.len()];
    let mut sub_st = vec![BroadPhaseResult::default(); sub_pairs.len()];
    ws.broad_phase_batch(&refs[..200], &tfs[..200], &sub_pairs, &mut sub_ws)
        .unwrap();
    broad_phase_batch(&refs[..200], &tfs[..200], &sub_pairs, &mut sub_st).unwrap();
    for k in 0..sub_pairs.len() {
        assert_eq!(sub_ws[k].lower_bound_m(), sub_st[k].lower_bound_m());
    }

    // Transactional error preservation on extreme >1e150 overflow (triggers 2-pass fallback).
    let mut extreme_tfs = vec![tfs[0], tfs[2], tfs[6]];
    extreme_tfs[0] = Transform3::from_pos_rot_row_major([1e308, 0.0, 0.0], Transform3::IDENTITY.rot_row_major());
    extreme_tfs[1] = Transform3::from_pos_rot_row_major([-1e308, 0.0, 0.0], Transform3::IDENTITY.rot_row_major());
    let extreme_refs = [refs[0], refs[2], refs[6]];
    let extreme_pairs = [CollisionPairIndex::new(0, 2), CollisionPairIndex::new(0, 1)];
    let sentinel = sub_ws[0];
    let mut out_err = [sentinel, sentinel];
    let err = ws
        .broad_phase_batch(&extreme_refs, &extreme_tfs, &extreme_pairs, &mut out_err)
        .expect_err("1e308 - (-1e308) overflow must return NumericalError");
    assert_eq!(err.status(), Status::NumericalError);
    assert_eq!(out_err[0].lower_bound_m(), sentinel.lower_bound_m());
    assert_eq!(out_err[1].lower_bound_m(), sentinel.lower_bound_m());

    // CapacityExceeded leaves out_results untouched.
    let mut small_ws = BroadPhaseWorkspace::new(2).unwrap();
    let err_cap = small_ws
        .broad_phase_batch(&extreme_refs, &tfs[..3], &extreme_pairs, &mut out_err)
        .expect_err("3 shapes > capacity 2");
    assert_eq!(err_cap.status(), Status::CapacityExceeded);
    assert_eq!(out_err[0].lower_bound_m(), sentinel.lower_bound_m());

    // Cross-thread Send transfer of BroadPhaseWorkspace.
    let refs_count = 16usize;
    let moved_shapes: Vec<CollisionShape> = (0..refs_count)
        .map(|i| sdk.create_sphere(0.05 + 0.002 * i as f64).unwrap())
        .collect();
    let moved_tfs = tfs[..refs_count].to_vec();
    let moved_pairs = [CollisionPairIndex::new(0, 1), CollisionPairIndex::new(2, 15)];
    let expected = [
        broad_phase_lower_bound(&moved_shapes[0], &moved_tfs[0], &moved_shapes[1], &moved_tfs[1])
            .unwrap(),
        broad_phase_lower_bound(
            &moved_shapes[2],
            &moved_tfs[2],
            &moved_shapes[15],
            &moved_tfs[15],
        )
        .unwrap(),
    ];
    let worker_out = thread::spawn(move || {
        let mut ws = ws;
        let r: Vec<CollisionShapeRef<'_>> = moved_shapes.iter().map(|s| s.as_shape_ref()).collect();
        let mut out = [BroadPhaseResult::default(); 2];
        ws.broad_phase_batch(&r, &moved_tfs, &moved_pairs, &mut out)
            .unwrap();
        [out[0].lower_bound_m(), out[1].lower_bound_m()]
    })
    .join()
    .expect("worker thread join");
    assert_eq!(worker_out, expected);
}

#[test]
fn witness_slopes_batch_convex_tiling_bit_exact_and_transactional() {
    let sdk = ControlSdk::connect().expect("connect");
    let cloud = fibonacci_sphere_vertices(256, 0.09);
    let cvx = sdk.create_convex_points(&cloud, 0.004).unwrap();
    let tf = Transform3::from_pos_rot_row_major([0.4, -0.3, 0.7], rot_xyz(0.35, -0.5, 0.8));
    let n: [f64; 3] = [0.6, -0.48, 0.64];
    let n_len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    let unit_n = [n[0] / n_len, n[1] / n_len, n[2] / n_len];
    let witness = [0.45, -0.34, 0.75];
    let ctx = cvx.prepare_witness_context(&tf, unit_n, witness).unwrap();

    // Cover counts across tile boundaries (1, 3, 4, 5, 15, 64, 70 > kStackBatch).
    for count in [1usize, 3, 4, 5, 15, 64, 70] {
        let tangents: Vec<[f64; 3]> = (0..count)
            .map(|j| {
                [
                    (0.29 * j as f64 + 0.1).cos(),
                    (0.43 * j as f64 - 0.2).sin(),
                    0.35 * (((j % 5) as f64) - 2.0),
                ]
            })
            .collect();
        let caps: Vec<f64> = (0..count).map(|j| 0.05 + 0.01 * (j % 12) as f64).collect();
        let mut b_pos = vec![-1.0_f64; count];
        let mut b_neg = vec![-1.0_f64; count];
        cvx.witness_slopes_batch(&ctx, &tf, &tangents, &caps, &mut b_pos, &mut b_neg)
            .unwrap();
        for j in 0..count {
            let (s_pos, s_neg) = cvx
                .witness_overhang_slopes(&ctx, &tf, tangents[j], caps[j])
                .unwrap();
            assert_eq!(
                b_pos[j].to_bits(),
                s_pos.to_bits(),
                "pos slope bit-mismatch at count={count} j={j}"
            );
            assert_eq!(
                b_neg[j].to_bits(),
                s_neg.to_bits(),
                "neg slope bit-mismatch at count={count} j={j}"
            );
        }
    }

    // Transactional preservation when an extreme tangent overflows `cap * d_loc` on count > 64.
    let mut tangents_err = vec![[1.0, 0.0, 0.0]; 68];
    tangents_err[66] = [1e308, 1e308, 1e308];
    let caps_err = vec![2.0; 68];
    let mut out_pos = vec![123.5_f64; 68];
    let mut out_neg = vec![456.5_f64; 68];
    let st = cvx
        .witness_slopes_batch(
            &ctx,
            &tf,
            &tangents_err,
            &caps_err,
            &mut out_pos,
            &mut out_neg,
        )
        .expect_err("extreme tangent overflow must return NumericalError");
    assert_eq!(st.status(), Status::NumericalError);
    assert!(out_pos.iter().all(|&v| v == 123.5));
    assert!(out_neg.iter().all(|&v| v == 456.5));
}
