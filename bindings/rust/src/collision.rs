//! Thin, zero-dependency, zero-allocation Rust binding over Gobot's
//! authoritative C++ real-time Coal collision backend and geometric query C ABI
//! (v1.2 / M1.4).
//!
//! # Architectural Contract
//! - All numerical and geometric algorithms (GJK/EPA distance + retry state
//!   machine, `SO(3)` rotation checks, transformed AABBs, broad-phase clearance
//!   lower bounds, rotational witness contexts, and witness overhang slopes)
//!   have a single authoritative implementation in Gobot C++ (`collision_coal.cpp`).
//! - Rust owns handle lifetimes, thread-safety markers (`CollisionShape: Send + Sync`,
//!   `CollisionSolver: Send + !Sync`), compile-time type safety (making it
//!   impossible to read a contact normal on `ConservativeStop` or `BeyondBound`),
//!   and zero-copy batch slice views (`#[repr(transparent)]`).

use core::ffi::CStr;
use core::fmt;
use core::marker::PhantomData;
use core::mem::size_of;
use core::ptr::{null, null_mut, NonNull};

use crate::error::{check_status, Error, Result, Status};
use crate::ffi;
use crate::handshake::ensure_control_profile_handshake;

/// Collision geometry primitive kind tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CollisionShapeKind {
    Sphere,
    Capsule,
    Box,
    Cylinder,
    Ellipsoid,
    Halfspace,
    Convex,
}

impl CollisionShapeKind {
    #[inline]
    pub(crate) fn from_raw(raw: ffi::GobotCollisionShapeKind) -> Result<Self> {
        match raw {
            ffi::GOBOT_COLLISION_SHAPE_SPHERE => Ok(Self::Sphere),
            ffi::GOBOT_COLLISION_SHAPE_CAPSULE => Ok(Self::Capsule),
            ffi::GOBOT_COLLISION_SHAPE_BOX => Ok(Self::Box),
            ffi::GOBOT_COLLISION_SHAPE_CYLINDER => Ok(Self::Cylinder),
            ffi::GOBOT_COLLISION_SHAPE_ELLIPSOID => Ok(Self::Ellipsoid),
            ffi::GOBOT_COLLISION_SHAPE_HALFSPACE => Ok(Self::Halfspace),
            ffi::GOBOT_COLLISION_SHAPE_CONVEX => Ok(Self::Convex),
            _ => Err(Error::new(
                Status::InternalError,
                "gobot_collision_shape_kind(unknown)",
            )),
        }
    }

    #[inline]
    pub const fn to_raw(self) -> i32 {
        match self {
            Self::Sphere => ffi::GOBOT_COLLISION_SHAPE_SPHERE,
            Self::Capsule => ffi::GOBOT_COLLISION_SHAPE_CAPSULE,
            Self::Box => ffi::GOBOT_COLLISION_SHAPE_BOX,
            Self::Cylinder => ffi::GOBOT_COLLISION_SHAPE_CYLINDER,
            Self::Ellipsoid => ffi::GOBOT_COLLISION_SHAPE_ELLIPSOID,
            Self::Halfspace => ffi::GOBOT_COLLISION_SHAPE_HALFSPACE,
            Self::Convex => ffi::GOBOT_COLLISION_SHAPE_CONVEX,
        }
    }

    pub fn as_str(self) -> &'static str {
        // SAFETY: `gobot_collision_shape_kind_string` always returns a static C string.
        let ptr = unsafe { ffi::gobot_collision_shape_kind_string(self.to_raw()) };
        if ptr.is_null() {
            return "UNKNOWN";
        }
        // SAFETY: static NUL-terminated ASCII string.
        unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or("UNKNOWN")
    }
}

impl fmt::Display for CollisionShapeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Diagnostic cause of a fail-closed [`ConservativeStop`] collision query outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CollisionStopReason {
    SolverUnconverged,
    DegenerateNormal,
}

impl CollisionStopReason {
    #[inline]
    pub(crate) const fn from_raw(raw: ffi::GobotCollisionStopReason) -> Self {
        match raw {
            ffi::GOBOT_COLLISION_STOP_DEGENERATE_NORMAL => Self::DegenerateNormal,
            _ => Self::SolverUnconverged,
        }
    }

    #[inline]
    pub const fn to_raw(self) -> i32 {
        match self {
            Self::SolverUnconverged => ffi::GOBOT_COLLISION_STOP_SOLVER_UNCONVERGED,
            Self::DegenerateNormal => ffi::GOBOT_COLLISION_STOP_DEGENERATE_NORMAL,
        }
    }

    pub fn as_str(self) -> &'static str {
        // SAFETY: returns a static NUL-terminated ASCII string.
        let ptr = unsafe { ffi::gobot_collision_stop_reason_string(self.to_raw()) };
        if ptr.is_null() {
            return "UNKNOWN";
        }
        // SAFETY: static NUL-terminated ASCII string.
        unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or("UNKNOWN")
    }
}

impl fmt::Display for CollisionStopReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Rigid 3D transform (`position` + row-major 3x3 `SO(3)` rotation matrix) matching
/// MuJoCo `xpos` / `xmat` layout directly.
///
/// `#[repr(transparent)]` over the C ABI descriptor so `&[Transform3]` passes
/// zero-copy directly to batch C ABI calls. Every C ABI call validates finiteness,
/// orthogonality (`|R^T R - I|_inf <= 1e-6`), and `|det(R) - 1| <= 1e-5`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform3 {
    pub(crate) raw: ffi::GobotTransform,
}

impl Transform3 {
    pub const IDENTITY: Self =
        Self::from_pos_rot_row_major([0.0; 3], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);

    #[inline]
    pub const fn from_pos_rot_row_major(position: [f64; 3], rot_row_major: [f64; 9]) -> Self {
        Self {
            raw: ffi::GobotTransform {
                struct_size: size_of::<ffi::GobotTransform>() as u32,
                reserved0: 0,
                position,
                rot_row_major,
            },
        }
    }

    #[inline]
    pub const fn from_pos_cols(position: [f64; 3], cols: [[f64; 3]; 3]) -> Self {
        Self::from_pos_rot_row_major(
            position,
            [
                cols[0][0], cols[1][0], cols[2][0], cols[0][1], cols[1][1], cols[2][1], cols[0][2],
                cols[1][2], cols[2][2],
            ],
        )
    }

    #[inline]
    pub const fn position(&self) -> [f64; 3] {
        self.raw.position
    }

    #[inline]
    pub const fn rot_row_major(&self) -> [f64; 9] {
        self.raw.rot_row_major
    }
}

impl Default for Transform3 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// World/target-frame axis-aligned bounding box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb3 {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

/// Zero-copy output slot for [`transform_aabbs`].
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AabbSlot {
    pub(crate) raw: ffi::GobotAabb,
}

impl AabbSlot {
    #[inline]
    pub const fn get(&self) -> Option<Aabb3> {
        if self.raw.valid != 0 {
            Some(Aabb3 {
                min: self.raw.min_xyz,
                max: self.raw.max_xyz,
            })
        } else {
            None
        }
    }
}

/// Local-frame conservative AABB and bounding sphere of a bounded shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalBounds {
    pub aabb: Aabb3,
    pub sphere_center: [f64; 3],
    pub sphere_radius: f64,
}

/// World/target-frame halfspace `{ x : dot(unit_normal, x) <= offset }`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HalfspaceWorld {
    pub unit_normal: [f64; 3],
    pub offset: f64,
}

/// Pre-allocated collision solver configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CollisionSolverConfig {
    pub gjk_max_iterations: u32,
    pub epa_max_iterations: u32,
    pub gjk_tolerance: f64,
    pub epa_tolerance: f64,
}

impl Default for CollisionSolverConfig {
    fn default() -> Self {
        Self {
            gjk_max_iterations: ffi::GOBOT_COLLISION_DEFAULT_GJK_MAX_ITER,
            epa_max_iterations: ffi::GOBOT_COLLISION_DEFAULT_EPA_MAX_ITER,
            gjk_tolerance: 1e-12,
            epa_tolerance: 1e-6,
        }
    }
}

impl CollisionSolverConfig {
    #[inline]
    pub(crate) const fn to_raw(self) -> ffi::GobotCollisionSolverConfig {
        ffi::GobotCollisionSolverConfig {
            struct_size: size_of::<ffi::GobotCollisionSolverConfig>() as u32,
            gjk_max_iterations: self.gjk_max_iterations,
            epa_max_iterations: self.epa_max_iterations,
            reserved0: 0,
            gjk_tolerance: self.gjk_tolerance,
            epa_tolerance: self.epa_tolerance,
        }
    }
}

/// Optional per-query controls for early-break upper bound and warm-start ray.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CollisionQueryOptions {
    pub distance_upper_bound: Option<f64>,
    pub hint_ray_a: Option<[f64; 3]>,
}

impl CollisionQueryOptions {
    #[inline]
    pub(crate) fn to_raw(self) -> ffi::GobotCollisionQueryOptions {
        ffi::GobotCollisionQueryOptions {
            struct_size: size_of::<ffi::GobotCollisionQueryOptions>() as u32,
            use_upper_bound: u32::from(self.distance_upper_bound.is_some()),
            use_hint_ray: u32::from(self.hint_ray_a.is_some()),
            reserved0: 0,
            distance_upper_bound: self.distance_upper_bound.unwrap_or(0.0),
            hint_ray_a: self.hint_ray_a.unwrap_or([0.0; 3]),
        }
    }
}

/// Certified exact contact/separation distance with verified unit normal (`A -> B`)
/// and finite witness points. Safe for downstream avoidance constraints.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CertifiedContact {
    pub distance_m: f64,
    pub normal_a_to_b: [f64; 3],
    pub point_a: [f64; 3],
    pub point_b: [f64; 3],
    pub penetrating: bool,
    pub updated_hint_ray_a: Option<[f64; 3]>,
}

/// Fail-closed conservative stop outcome.
///
/// Intentionally carries NO `normal_a_to_b` field so downstream controllers
/// cannot treat an unconverged or degenerate query as a valid avoidance direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConservativeStop {
    pub reason: CollisionStopReason,
    pub point_a: [f64; 3],
    pub point_b: [f64; 3],
}

/// Exhaustive algebraic outcome of a valid collision distance query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CollisionDistanceOutcome {
    Certified(CertifiedContact),
    BeyondBound {
        lower_bound_m: f64,
        updated_hint_ray_a: Option<[f64; 3]>,
    },
    ConservativeStop(ConservativeStop),
}

impl CollisionDistanceOutcome {
    #[inline]
    pub(crate) fn from_raw(raw: &ffi::GobotCollisionDistanceResult) -> Self {
        let updated_hint_ray_a = if raw.hint_updated != 0 {
            Some(raw.updated_hint_ray_a)
        } else {
            None
        };
        match raw.query_status {
            ffi::GOBOT_COLLISION_QUERY_CERTIFIED if raw.normal_valid != 0 => {
                Self::Certified(CertifiedContact {
                    distance_m: raw.distance_m,
                    normal_a_to_b: raw.normal_a_to_b,
                    point_a: raw.point_a,
                    point_b: raw.point_b,
                    penetrating: raw.penetrating != 0,
                    updated_hint_ray_a,
                })
            }
            ffi::GOBOT_COLLISION_QUERY_BEYOND_BOUND => Self::BeyondBound {
                lower_bound_m: raw.lower_bound_m,
                updated_hint_ray_a,
            },
            _ => Self::ConservativeStop(ConservativeStop {
                reason: CollisionStopReason::from_raw(raw.stop_reason),
                point_a: raw.point_a,
                point_b: raw.point_b,
            }),
        }
    }
}

/// Zero-copy output slot for [`CollisionSolver::distance_batch`].
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CollisionDistanceSlot {
    pub(crate) raw: ffi::GobotCollisionDistanceResult,
}

impl CollisionDistanceSlot {
    #[inline]
    pub fn outcome(&self) -> CollisionDistanceOutcome {
        CollisionDistanceOutcome::from_raw(&self.raw)
    }
}

/// Zero-copy index pair for [`broad_phase_batch`].
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CollisionPairIndex {
    pub(crate) raw: ffi::GobotCollisionPairIndex,
}

impl CollisionPairIndex {
    #[inline]
    pub const fn new(index_a: u32, index_b: u32) -> Self {
        Self {
            raw: ffi::GobotCollisionPairIndex { index_a, index_b },
        }
    }

    #[inline]
    pub const fn index_a(self) -> u32 {
        self.raw.index_a
    }

    #[inline]
    pub const fn index_b(self) -> u32 {
        self.raw.index_b
    }
}

/// Zero-copy output slot for [`broad_phase_batch`].
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BroadPhaseResult {
    pub(crate) raw: ffi::GobotCollisionBroadPhaseResult,
}

impl BroadPhaseResult {
    /// Returns `Some(lower_bound_m)` for bounded-bounded and bounded-halfspace pairs,
    /// or `None` for unsupported `Halfspace`-vs-`Halfspace` pairs.
    #[inline]
    pub const fn lower_bound_m(&self) -> Option<f64> {
        if self.raw.is_valid_pair != 0 {
            Some(self.raw.lower_bound_m)
        } else {
            None
        }
    }
}

/// Zero-copy query descriptor for [`CollisionSolver::distance_batch`].
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CollisionBatchQuery {
    pub(crate) raw: ffi::GobotCollisionBatchQuery,
}

impl CollisionBatchQuery {
    #[inline]
    pub const fn new(index_a: u32, index_b: u32) -> Self {
        Self {
            raw: ffi::GobotCollisionBatchQuery {
                struct_size: size_of::<ffi::GobotCollisionBatchQuery>() as u32,
                index_a,
                index_b,
                use_upper_bound: 0,
                use_hint_ray: 0,
                reserved0: 0,
                distance_upper_bound: 0.0,
                hint_ray_a: [0.0; 3],
            },
        }
    }

    #[inline]
    pub const fn with_upper_bound(mut self, distance_upper_bound: f64) -> Self {
        self.raw.use_upper_bound = 1;
        self.raw.distance_upper_bound = distance_upper_bound;
        self
    }

    #[inline]
    pub const fn with_hint_ray(mut self, hint_ray_a: [f64; 3]) -> Self {
        self.raw.use_hint_ray = 1;
        self.raw.hint_ray_a = hint_ray_a;
        self
    }
}

/// Stack-allocatable precomputed witness context created by
/// [`CollisionShape::prepare_witness_context`].
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct WitnessContext {
    pub(crate) raw: ffi::GobotCollisionWitnessContext,
}

impl WitnessContext {
    /// Non-negative GJK numerical slack `max(0, h_core(n) - n · core_witness)` (m).
    #[inline]
    pub const fn witness_support_slack_m(&self) -> f64 {
        self.raw.witness_support_slack_m
    }

    #[inline]
    pub const fn is_isotropic_sphere(&self) -> bool {
        self.raw.is_isotropic_sphere != 0
    }
}

/// Borrowed transparent shape pointer for zero-copy batch queries (`transform_aabbs`,
/// `broad_phase_batch`, `CollisionSolver::distance_batch`).
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct CollisionShapeRef<'a> {
    raw: NonNull<ffi::GobotCollisionShape>,
    _marker: PhantomData<&'a CollisionShape>,
}

// SAFETY: `CollisionShape` is immutable and `Send + Sync`.
unsafe impl Send for CollisionShapeRef<'_> {}
unsafe impl Sync for CollisionShapeRef<'_> {}

/// Immutable real-time collision shape handle backed by Gobot's isolated
/// `gobot_coal_rt` backend.
///
/// Safe to share across threads (`Send + Sync`); all mutable solver state lives
/// inside [`CollisionSolver`].
#[repr(transparent)]
pub struct CollisionShape {
    raw: NonNull<ffi::GobotCollisionShape>,
}

// SAFETY: `gobot_collision_shape_t` is strictly immutable after construction.
unsafe impl Send for CollisionShape {}
unsafe impl Sync for CollisionShape {}

impl Drop for CollisionShape {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was created by `gobot_collision_shape_create_*`.
        unsafe { ffi::gobot_collision_shape_destroy(self.raw.as_ptr()) };
    }
}

impl CollisionShape {
    #[inline]
    pub const fn as_shape_ref(&self) -> CollisionShapeRef<'_> {
        CollisionShapeRef {
            raw: self.raw,
            _marker: PhantomData,
        }
    }

    #[inline]
    fn from_raw_ptr(ptr: *mut ffi::GobotCollisionShape, ctx: &'static str) -> Result<Self> {
        let raw = NonNull::new(ptr).ok_or_else(|| Error::new(Status::InternalError, ctx))?;
        Ok(Self { raw })
    }

    pub(crate) fn sphere_unchecked(radius: f64) -> Result<Self> {
        let mut ptr: *mut ffi::GobotCollisionShape = null_mut();
        // SAFETY: valid output pointer.
        let st = unsafe { ffi::gobot_collision_shape_create_sphere(radius, &mut ptr) };
        check_status(st, "gobot_collision_shape_create_sphere")?;
        Self::from_raw_ptr(ptr, "gobot_collision_shape_create_sphere")
    }

    pub fn sphere(radius: f64) -> Result<Self> {
        ensure_control_profile_handshake()?;
        Self::sphere_unchecked(radius)
    }

    pub(crate) fn capsule_unchecked(radius: f64, half_length: f64) -> Result<Self> {
        let mut ptr: *mut ffi::GobotCollisionShape = null_mut();
        let st =
            unsafe { ffi::gobot_collision_shape_create_capsule(radius, half_length, &mut ptr) };
        check_status(st, "gobot_collision_shape_create_capsule")?;
        Self::from_raw_ptr(ptr, "gobot_collision_shape_create_capsule")
    }

    pub fn capsule(radius: f64, half_length: f64) -> Result<Self> {
        ensure_control_profile_handshake()?;
        Self::capsule_unchecked(radius, half_length)
    }

    pub(crate) fn box_half_extents_unchecked(half_extents: [f64; 3]) -> Result<Self> {
        let mut ptr: *mut ffi::GobotCollisionShape = null_mut();
        let st = unsafe {
            ffi::gobot_collision_shape_create_box(
                half_extents[0],
                half_extents[1],
                half_extents[2],
                &mut ptr,
            )
        };
        check_status(st, "gobot_collision_shape_create_box")?;
        Self::from_raw_ptr(ptr, "gobot_collision_shape_create_box")
    }

    pub fn box_half_extents(half_extents: [f64; 3]) -> Result<Self> {
        ensure_control_profile_handshake()?;
        Self::box_half_extents_unchecked(half_extents)
    }

    pub(crate) fn cylinder_unchecked(radius: f64, half_length: f64) -> Result<Self> {
        let mut ptr: *mut ffi::GobotCollisionShape = null_mut();
        let st =
            unsafe { ffi::gobot_collision_shape_create_cylinder(radius, half_length, &mut ptr) };
        check_status(st, "gobot_collision_shape_create_cylinder")?;
        Self::from_raw_ptr(ptr, "gobot_collision_shape_create_cylinder")
    }

    pub fn cylinder(radius: f64, half_length: f64) -> Result<Self> {
        ensure_control_profile_handshake()?;
        Self::cylinder_unchecked(radius, half_length)
    }

    pub(crate) fn ellipsoid_unchecked(radii: [f64; 3]) -> Result<Self> {
        let mut ptr: *mut ffi::GobotCollisionShape = null_mut();
        let st = unsafe {
            ffi::gobot_collision_shape_create_ellipsoid(radii[0], radii[1], radii[2], &mut ptr)
        };
        check_status(st, "gobot_collision_shape_create_ellipsoid")?;
        Self::from_raw_ptr(ptr, "gobot_collision_shape_create_ellipsoid")
    }

    pub fn ellipsoid(radii: [f64; 3]) -> Result<Self> {
        ensure_control_profile_handshake()?;
        Self::ellipsoid_unchecked(radii)
    }

    pub(crate) fn halfspace_unchecked(normal: [f64; 3], offset: f64) -> Result<Self> {
        let mut ptr: *mut ffi::GobotCollisionShape = null_mut();
        let st = unsafe {
            ffi::gobot_collision_shape_create_halfspace(normal.as_ptr(), offset, &mut ptr)
        };
        check_status(st, "gobot_collision_shape_create_halfspace")?;
        Self::from_raw_ptr(ptr, "gobot_collision_shape_create_halfspace")
    }

    pub fn halfspace(normal: [f64; 3], offset: f64) -> Result<Self> {
        ensure_control_profile_handshake()?;
        Self::halfspace_unchecked(normal, offset)
    }

    pub(crate) fn convex_points_unchecked(
        points: &[[f64; 3]],
        swept_sphere_radius: f64,
    ) -> Result<Self> {
        let mut ptr: *mut ffi::GobotCollisionShape = null_mut();
        let pts_ptr = if points.is_empty() {
            null()
        } else {
            points.as_ptr().cast::<f64>()
        };
        // SAFETY: `&[[f64; 3]]` is contiguously laid out as `points.len() * 3` `f64`s.
        let st = unsafe {
            ffi::gobot_collision_shape_create_convex(
                pts_ptr,
                points.len() as u64,
                swept_sphere_radius,
                &mut ptr,
            )
        };
        check_status(st, "gobot_collision_shape_create_convex")?;
        Self::from_raw_ptr(ptr, "gobot_collision_shape_create_convex")
    }

    pub fn convex_points(points: &[[f64; 3]], swept_sphere_radius: f64) -> Result<Self> {
        ensure_control_profile_handshake()?;
        Self::convex_points_unchecked(points, swept_sphere_radius)
    }

    #[inline]
    pub fn kind(&self) -> Result<CollisionShapeKind> {
        let mut raw_kind: ffi::GobotCollisionShapeKind = -1;
        let st = unsafe { ffi::gobot_collision_shape_kind(self.raw.as_ptr(), &mut raw_kind) };
        check_status(st, "gobot_collision_shape_kind")?;
        CollisionShapeKind::from_raw(raw_kind)
    }

    #[inline]
    pub fn convex_vertex_count(&self) -> Result<usize> {
        let mut n: u64 = 0;
        let st =
            unsafe { ffi::gobot_collision_shape_convex_vertex_count(self.raw.as_ptr(), &mut n) };
        check_status(st, "gobot_collision_shape_convex_vertex_count")?;
        Ok(n as usize)
    }

    /// Returns conservative local AABB and bounding sphere, or `Ok(None)` for `Halfspace`.
    #[inline]
    pub fn local_bounds(&self) -> Result<Option<LocalBounds>> {
        let mut raw = ffi::GobotCollisionLocalBounds::default();
        let st = unsafe { ffi::gobot_collision_shape_local_bounds(self.raw.as_ptr(), &mut raw) };
        check_status(st, "gobot_collision_shape_local_bounds")?;
        if raw.is_bounded != 0 {
            Ok(Some(LocalBounds {
                aabb: Aabb3 {
                    min: raw.aabb_min,
                    max: raw.aabb_max,
                },
                sphere_center: raw.sphere_center,
                sphere_radius: raw.sphere_radius,
            }))
        } else {
            Ok(None)
        }
    }

    /// Evaluates exact/conservative world-frame AABB in C++ (`Ok(None)` for `Halfspace`).
    #[inline]
    pub fn transformed_aabb(&self, tf: &Transform3) -> Result<Option<Aabb3>> {
        let mut raw = ffi::GobotAabb::default();
        let st =
            unsafe { ffi::gobot_collision_transform_aabb(self.raw.as_ptr(), &tf.raw, &mut raw) };
        check_status(st, "gobot_collision_transform_aabb")?;
        Ok(AabbSlot { raw }.get())
    }

    /// Evaluates transformed halfspace plane in C++ (`Ok(None)` for bounded shapes).
    #[inline]
    pub fn transformed_halfspace(&self, tf: &Transform3) -> Result<Option<HalfspaceWorld>> {
        let mut raw = ffi::GobotCollisionHalfspaceWorld::default();
        let st = unsafe {
            ffi::gobot_collision_transform_halfspace(self.raw.as_ptr(), &tf.raw, &mut raw)
        };
        check_status(st, "gobot_collision_transform_halfspace")?;
        if raw.valid != 0 {
            Ok(Some(HalfspaceWorld {
                unit_normal: raw.unit_normal,
                offset: raw.offset,
            }))
        } else {
            Ok(None)
        }
    }

    /// Precomputes local-frame witness support data in C++ for rotational overhang slopes.
    ///
    /// `outward_normal_base` MUST be a unit vector pointing strictly OUT of `self`.
    /// Returns `Err(Status::Unsupported)` for `Halfspace`.
    #[inline]
    pub fn prepare_witness_context(
        &self,
        tf: &Transform3,
        outward_normal_base: [f64; 3],
        witness_base: [f64; 3],
    ) -> Result<WitnessContext> {
        let mut raw = ffi::GobotCollisionWitnessContext::default();
        let st = unsafe {
            ffi::gobot_collision_prepare_witness_context(
                self.raw.as_ptr(),
                &tf.raw,
                outward_normal_base.as_ptr(),
                witness_base.as_ptr(),
                &mut raw,
            )
        };
        check_status(st, "gobot_collision_prepare_witness_context")?;
        Ok(WitnessContext { raw })
    }

    /// Evaluates directional rotational witness-switching overhang slopes `(slope_pos, slope_neg)`
    /// (m/rad) in C++. Zero heap allocations.
    #[inline]
    pub fn witness_overhang_slopes(
        &self,
        ctx: &WitnessContext,
        tf: &Transform3,
        tangent_dir_base: [f64; 3],
        cap_angle_rad: f64,
    ) -> Result<(f64, f64)> {
        let mut s_pos = 0.0_f64;
        let mut s_neg = 0.0_f64;
        let st = unsafe {
            ffi::gobot_collision_witness_overhang_slopes(
                self.raw.as_ptr(),
                &ctx.raw,
                &tf.raw,
                tangent_dir_base.as_ptr(),
                cap_angle_rad,
                &mut s_pos,
                &mut s_neg,
            )
        };
        check_status(st, "gobot_collision_witness_overhang_slopes")?;
        Ok((s_pos, s_neg))
    }

    /// Batch-evaluates rotational witness-switching overhang slopes across `count` DOFs
    /// in a single FFI call (zero heap allocations, zero copies).
    #[inline]
    pub fn witness_slopes_batch(
        &self,
        ctx: &WitnessContext,
        tf: &Transform3,
        tangent_dirs_base: &[[f64; 3]],
        cap_angles_rad: &[f64],
        out_slopes_pos: &mut [f64],
        out_slopes_neg: &mut [f64],
    ) -> Result<()> {
        let count = cap_angles_rad.len();
        if tangent_dirs_base.len() != count
            || out_slopes_pos.len() != count
            || out_slopes_neg.len() != count
        {
            return Err(Error::new(
                Status::DimensionMismatch,
                "gobot_collision_witness_slopes_batch",
            ));
        }
        let dirs_ptr = if count == 0 {
            null()
        } else {
            tangent_dirs_base.as_ptr().cast::<f64>()
        };
        let caps_ptr = if count == 0 {
            null()
        } else {
            cap_angles_rad.as_ptr()
        };
        let pos_ptr = if count == 0 {
            null_mut()
        } else {
            out_slopes_pos.as_mut_ptr()
        };
        let neg_ptr = if count == 0 {
            null_mut()
        } else {
            out_slopes_neg.as_mut_ptr()
        };
        let st = unsafe {
            ffi::gobot_collision_witness_slopes_batch(
                self.raw.as_ptr(),
                &ctx.raw,
                &tf.raw,
                dirs_ptr,
                caps_ptr,
                count as u64,
                pos_ptr,
                neg_ptr,
            )
        };
        check_status(st, "gobot_collision_witness_slopes_batch")
    }
}

/// Pre-allocated real-time GJK/EPA collision solver workspace.
///
/// Supports ownership transfer across threads (`Send`), e.g., constructed on a
/// 500 Hz host thread and moved to a 250 Hz WBC worker thread, while intentionally
/// remaining `!Sync`:
///
/// ```compile_fail
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<gobot::CollisionSolver>();
/// ```
pub struct CollisionSolver {
    raw: NonNull<ffi::GobotCollisionSolver>,
    _not_sync: PhantomData<*mut ()>,
}

// SAFETY: `gobot_collision_solver_t` owns private mutable GJK/EPA storage with no
// shared global mutable state; every query checks the active executing thread's FP env.
unsafe impl Send for CollisionSolver {}

impl Drop for CollisionSolver {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was created by `gobot_collision_solver_create`.
        unsafe { ffi::gobot_collision_solver_destroy(self.raw.as_ptr()) };
    }
}

impl CollisionSolver {
    pub(crate) fn new_unchecked_handshake(config: Option<&CollisionSolverConfig>) -> Result<Self> {
        let raw_cfg = config.map(|c| c.to_raw());
        let cfg_ptr = raw_cfg.as_ref().map_or(null(), |c| c as *const _);
        let mut ptr: *mut ffi::GobotCollisionSolver = null_mut();
        let st = unsafe { ffi::gobot_collision_solver_create(cfg_ptr, &mut ptr) };
        check_status(st, "gobot_collision_solver_create")?;
        let raw = NonNull::new(ptr)
            .ok_or_else(|| Error::new(Status::InternalError, "gobot_collision_solver_create"))?;
        Ok(Self {
            raw,
            _not_sync: PhantomData,
        })
    }

    pub fn new() -> Result<Self> {
        ensure_control_profile_handshake()?;
        Self::new_unchecked_handshake(None)
    }

    pub fn with_config(config: &CollisionSolverConfig) -> Result<Self> {
        ensure_control_profile_handshake()?;
        Self::new_unchecked_handshake(Some(config))
    }

    #[inline]
    pub fn config(&self) -> Result<CollisionSolverConfig> {
        let mut raw = ffi::GobotCollisionSolverConfig::default();
        let st = unsafe { ffi::gobot_collision_solver_config(self.raw.as_ptr(), &mut raw) };
        check_status(st, "gobot_collision_solver_config")?;
        Ok(CollisionSolverConfig {
            gjk_max_iterations: raw.gjk_max_iterations,
            epa_max_iterations: raw.epa_max_iterations,
            gjk_tolerance: raw.gjk_tolerance,
            epa_tolerance: raw.epa_tolerance,
        })
    }

    /// Evaluates exact signed surface distance (`A -> B`) with zero hot-loop heap allocations.
    #[inline]
    pub fn distance(
        &mut self,
        shape_a: &CollisionShape,
        tf_a: &Transform3,
        shape_b: &CollisionShape,
        tf_b: &Transform3,
    ) -> Result<CollisionDistanceOutcome> {
        let mut out = ffi::GobotCollisionDistanceResult::default();
        let st = unsafe {
            ffi::gobot_collision_distance(
                self.raw.as_ptr(),
                shape_a.raw.as_ptr(),
                &tf_a.raw,
                shape_b.raw.as_ptr(),
                &tf_b.raw,
                null(),
                &mut out,
            )
        };
        check_status(st, "gobot_collision_distance")?;
        Ok(CollisionDistanceOutcome::from_raw(&out))
    }

    /// Evaluates signed distance with optional early-break upper bound and/or warm-start ray.
    #[inline]
    pub fn distance_with_options(
        &mut self,
        shape_a: &CollisionShape,
        tf_a: &Transform3,
        shape_b: &CollisionShape,
        tf_b: &Transform3,
        options: &CollisionQueryOptions,
    ) -> Result<CollisionDistanceOutcome> {
        let raw_opt = options.to_raw();
        let mut out = ffi::GobotCollisionDistanceResult::default();
        let st = unsafe {
            ffi::gobot_collision_distance(
                self.raw.as_ptr(),
                shape_a.raw.as_ptr(),
                &tf_a.raw,
                shape_b.raw.as_ptr(),
                &tf_b.raw,
                &raw_opt,
                &mut out,
            )
        };
        check_status(st, "gobot_collision_distance")?;
        Ok(CollisionDistanceOutcome::from_raw(&out))
    }

    /// Zero-copy, zero-allocation batch distance query across `queries.len()` pairs
    /// sharing `shapes` and `transforms`.
    #[inline]
    pub fn distance_batch(
        &mut self,
        shapes: &[CollisionShapeRef<'_>],
        transforms: &[Transform3],
        queries: &[CollisionBatchQuery],
        out_results: &mut [CollisionDistanceSlot],
    ) -> Result<()> {
        if shapes.len() != transforms.len() || queries.len() != out_results.len() {
            return Err(Error::new(
                Status::DimensionMismatch,
                "gobot_collision_distance_batch",
            ));
        }
        let shapes_ptr = if shapes.is_empty() {
            null()
        } else {
            shapes.as_ptr().cast::<*const ffi::GobotCollisionShape>()
        };
        let tfs_ptr = if transforms.is_empty() {
            null()
        } else {
            transforms.as_ptr().cast::<ffi::GobotTransform>()
        };
        let queries_ptr = if queries.is_empty() {
            null()
        } else {
            queries.as_ptr().cast::<ffi::GobotCollisionBatchQuery>()
        };
        let out_ptr = if out_results.is_empty() {
            null_mut()
        } else {
            out_results
                .as_mut_ptr()
                .cast::<ffi::GobotCollisionDistanceResult>()
        };
        let st = unsafe {
            ffi::gobot_collision_distance_batch(
                self.raw.as_ptr(),
                shapes_ptr,
                tfs_ptr,
                shapes.len() as u64,
                queries_ptr,
                queries.len() as u64,
                out_ptr,
            )
        };
        check_status(st, "gobot_collision_distance_batch")
    }
}

/// Batch-transforms world-frame AABBs in a single FFI call (zero allocations, zero copies).
pub fn transform_aabbs(
    shapes: &[CollisionShapeRef<'_>],
    transforms: &[Transform3],
    out_aabbs: &mut [AabbSlot],
) -> Result<()> {
    ensure_control_profile_handshake()?;
    if shapes.len() != transforms.len() || shapes.len() != out_aabbs.len() {
        return Err(Error::new(
            Status::DimensionMismatch,
            "gobot_collision_transform_aabbs",
        ));
    }
    let count = shapes.len();
    let shapes_ptr = if count == 0 {
        null()
    } else {
        shapes.as_ptr().cast::<*const ffi::GobotCollisionShape>()
    };
    let tfs_ptr = if count == 0 {
        null()
    } else {
        transforms.as_ptr().cast::<ffi::GobotTransform>()
    };
    let out_ptr = if count == 0 {
        null_mut()
    } else {
        out_aabbs.as_mut_ptr().cast::<ffi::GobotAabb>()
    };
    let st =
        unsafe { ffi::gobot_collision_transform_aabbs(shapes_ptr, tfs_ptr, count as u64, out_ptr) };
    check_status(st, "gobot_collision_transform_aabbs")
}

/// Evaluates broad-phase surface clearance lower bound in C++.
/// Returns `Ok(None)` for unsupported `Halfspace`-vs-`Halfspace`.
pub fn broad_phase_lower_bound(
    shape_a: &CollisionShape,
    tf_a: &Transform3,
    shape_b: &CollisionShape,
    tf_b: &Transform3,
) -> Result<Option<f64>> {
    ensure_control_profile_handshake()?;
    let mut raw = ffi::GobotCollisionBroadPhaseResult::default();
    let st = unsafe {
        ffi::gobot_collision_broad_phase_lower_bound(
            shape_a.raw.as_ptr(),
            &tf_a.raw,
            shape_b.raw.as_ptr(),
            &tf_b.raw,
            &mut raw,
        )
    };
    check_status(st, "gobot_collision_broad_phase_lower_bound")?;
    Ok(BroadPhaseResult { raw }.lower_bound_m())
}

/// Pre-allocated broad-phase workspace caching per-shape world bounding spheres
/// and halfspace planes once per frame (zero hot-loop allocations, zero unbounded
/// stack usage).
///
/// Supports ownership transfer across threads (`Send`) while remaining `!Sync`:
///
/// ```compile_fail
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<gobot::BroadPhaseWorkspace>();
/// ```
pub struct BroadPhaseWorkspace {
    raw: NonNull<ffi::GobotCollisionBroadPhaseWorkspace>,
    _not_sync: PhantomData<*mut ()>,
}

// SAFETY: `gobot_collision_broad_phase_workspace_t` owns private per-frame cache
// storage with no shared global mutable state; every call checks active-thread FP env.
unsafe impl Send for BroadPhaseWorkspace {}

impl Drop for BroadPhaseWorkspace {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was created by `gobot_collision_broad_phase_workspace_create`.
        unsafe { ffi::gobot_collision_broad_phase_workspace_destroy(self.raw.as_ptr()) };
    }
}

impl BroadPhaseWorkspace {
    pub(crate) fn new_unchecked_handshake(max_shapes: usize) -> Result<Self> {
        let mut ptr: *mut ffi::GobotCollisionBroadPhaseWorkspace = null_mut();
        let st = unsafe {
            ffi::gobot_collision_broad_phase_workspace_create(max_shapes as u64, &mut ptr)
        };
        check_status(st, "gobot_collision_broad_phase_workspace_create")?;
        let raw = NonNull::new(ptr).ok_or_else(|| {
            Error::new(
                Status::InternalError,
                "gobot_collision_broad_phase_workspace_create",
            )
        })?;
        Ok(Self {
            raw,
            _not_sync: PhantomData,
        })
    }

    pub fn new(max_shapes: usize) -> Result<Self> {
        ensure_control_profile_handshake()?;
        Self::new_unchecked_handshake(max_shapes)
    }

    #[inline]
    pub fn capacity(&self) -> Result<usize> {
        let mut cap: u64 = 0;
        let st = unsafe {
            ffi::gobot_collision_broad_phase_workspace_capacity(self.raw.as_ptr(), &mut cap)
        };
        check_status(st, "gobot_collision_broad_phase_workspace_capacity")?;
        Ok(cap as usize)
    }

    /// Evaluates broad-phase surface clearance lower bounds across `pairs` using
    /// per-shape precomputed world bounding spheres and halfspaces in `self`.
    /// Performs zero hot-loop heap allocations and leaves `out_results` untouched
    /// on any error.
    #[inline]
    pub fn broad_phase_batch(
        &mut self,
        shapes: &[CollisionShapeRef<'_>],
        transforms: &[Transform3],
        pairs: &[CollisionPairIndex],
        out_results: &mut [BroadPhaseResult],
    ) -> Result<()> {
        if shapes.len() != transforms.len() || pairs.len() != out_results.len() {
            return Err(Error::new(
                Status::DimensionMismatch,
                "gobot_collision_broad_phase_batch_with_workspace",
            ));
        }
        let shapes_ptr = if shapes.is_empty() {
            null()
        } else {
            shapes.as_ptr().cast::<*const ffi::GobotCollisionShape>()
        };
        let tfs_ptr = if transforms.is_empty() {
            null()
        } else {
            transforms.as_ptr().cast::<ffi::GobotTransform>()
        };
        let pairs_ptr = if pairs.is_empty() {
            null()
        } else {
            pairs.as_ptr().cast::<ffi::GobotCollisionPairIndex>()
        };
        let out_ptr = if out_results.is_empty() {
            null_mut()
        } else {
            out_results
                .as_mut_ptr()
                .cast::<ffi::GobotCollisionBroadPhaseResult>()
        };
        let st = unsafe {
            ffi::gobot_collision_broad_phase_batch_with_workspace(
                self.raw.as_ptr(),
                shapes_ptr,
                tfs_ptr,
                shapes.len() as u64,
                pairs_ptr,
                pairs.len() as u64,
                out_ptr,
            )
        };
        check_status(st, "gobot_collision_broad_phase_batch_with_workspace")
    }
}

/// Batch-evaluates broad-phase surface clearance lower bounds in a single FFI call
/// (zero allocations, zero copies).
pub fn broad_phase_batch(
    shapes: &[CollisionShapeRef<'_>],
    transforms: &[Transform3],
    pairs: &[CollisionPairIndex],
    out_results: &mut [BroadPhaseResult],
) -> Result<()> {
    ensure_control_profile_handshake()?;
    if shapes.len() != transforms.len() || pairs.len() != out_results.len() {
        return Err(Error::new(
            Status::DimensionMismatch,
            "gobot_collision_broad_phase_batch",
        ));
    }
    let shapes_ptr = if shapes.is_empty() {
        null()
    } else {
        shapes.as_ptr().cast::<*const ffi::GobotCollisionShape>()
    };
    let tfs_ptr = if transforms.is_empty() {
        null()
    } else {
        transforms.as_ptr().cast::<ffi::GobotTransform>()
    };
    let pairs_ptr = if pairs.is_empty() {
        null()
    } else {
        pairs.as_ptr().cast::<ffi::GobotCollisionPairIndex>()
    };
    let out_ptr = if out_results.is_empty() {
        null_mut()
    } else {
        out_results
            .as_mut_ptr()
            .cast::<ffi::GobotCollisionBroadPhaseResult>()
    };
    let st = unsafe {
        ffi::gobot_collision_broad_phase_batch(
            shapes_ptr,
            tfs_ptr,
            shapes.len() as u64,
            pairs_ptr,
            pairs.len() as u64,
            out_ptr,
        )
    };
    check_status(st, "gobot_collision_broad_phase_batch")
}

// Compile-time layout locks for zero-copy transparent batch views.
const _: () = {
    assert!(size_of::<CollisionShape>() == size_of::<*const ffi::GobotCollisionShape>());
    assert!(size_of::<CollisionShapeRef<'_>>() == size_of::<*const ffi::GobotCollisionShape>());
    assert!(size_of::<Transform3>() == size_of::<ffi::GobotTransform>());
    assert!(size_of::<AabbSlot>() == size_of::<ffi::GobotAabb>());
    assert!(size_of::<CollisionPairIndex>() == size_of::<ffi::GobotCollisionPairIndex>());
    assert!(size_of::<BroadPhaseResult>() == size_of::<ffi::GobotCollisionBroadPhaseResult>());
    assert!(size_of::<CollisionBatchQuery>() == size_of::<ffi::GobotCollisionBatchQuery>());
    assert!(size_of::<CollisionDistanceSlot>() == size_of::<ffi::GobotCollisionDistanceResult>());
    assert!(size_of::<WitnessContext>() == size_of::<ffi::GobotCollisionWitnessContext>());
};
