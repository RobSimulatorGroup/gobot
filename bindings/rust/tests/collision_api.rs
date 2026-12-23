//! Integration tests for Gobot M1.4 real-time Coal collision Rust SDK (C ABI v1.2).

use std::sync::Arc;
use std::thread;

use gobot::{
    broad_phase_batch, broad_phase_lower_bound, transform_aabbs, AabbSlot, BroadPhaseResult,
    CollisionBatchQuery, CollisionDistanceOutcome, CollisionDistanceSlot, CollisionPairIndex,
    CollisionQueryOptions, CollisionShape, CollisionShapeKind, CollisionShapeRef, CollisionSolver,
    CollisionSolverConfig, ControlSdk, Status, Transform3,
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
