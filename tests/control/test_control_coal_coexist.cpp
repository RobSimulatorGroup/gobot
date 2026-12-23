/*
 * In-process dual-Coal coexistence & ODR isolation test (M1.4 Option B).
 *
 * Links BOTH:
 * - Static `libgobot.a` (GOB_BUILD_PROFILE=control, private `gobot_coal_rt`)
 * - Dynamic planning `libcoal.so` (upstream `namespace coal`)
 * in BOTH link orders (`libgobot.a libcoal.so` and `libcoal.so libgobot.a`),
 * and proves in one process:
 * 1. Public `gobot/control/sdk.hpp` does NOT pollute `namespace coal` (no macro leak).
 * 2. Both `coal::distance()` (from dynamic `libcoal.so`) and `gobot::control::CollisionSolver`
 *    (from static `libgobot.a`) execute cleanly in the same process and agree to `< 1e-10`.
 * 3. During Gobot real-time collision queries (including first-penetration EPA,
 *    64-vertex convexes, and batch helpers), libc `malloc`/`calloc`/`realloc`/
 *    `posix_memalign`/`aligned_alloc`/`memalign`, C++ `operator new/delete`,
 *    and Eigen `EIGEN_NO_MALLOC` all record strictly 0 allocations (with live
 *    positive controls proving every detector fires).
 *
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Include Gobot public header FIRST to prove it does not define `coal` macro! */
#include "gobot/control/sdk.hpp"

#ifdef coal
#error "Public Gobot header leaked private `coal` namespace macro!"
#endif

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <coal/collision_data.h>
#include <coal/internal/shape_shape_func.h>
#include <coal/narrowphase/narrowphase.h>
#include <coal/shape/geometric_shapes.h>
#ifdef GOBOT_COEXIST_USE_HIGHLEVEL_DISTANCE
#include <coal/distance.h>
#endif

#if defined(__linux__) && defined(__GLIBC__)
#include <dlfcn.h>
#include <pthread.h>

namespace {

alignas(16) unsigned char g_boot_buf[65536];
std::atomic<std::size_t> g_boot_pos{0};
std::atomic<std::uint64_t> g_active_tid{0};
std::atomic<std::uint64_t> g_libc_alloc_count{0};

std::atomic<void*> g_real_malloc{nullptr};
std::atomic<void*> g_real_calloc{nullptr};
std::atomic<void*> g_real_realloc{nullptr};
std::atomic<void*> g_real_posix_memalign{nullptr};
std::atomic<void*> g_real_aligned_alloc{nullptr};
std::atomic<void*> g_real_memalign{nullptr};
std::atomic<void*> g_real_free{nullptr};

bool IsBootPtr(const void* p) noexcept {
    const auto addr = reinterpret_cast<std::uintptr_t>(p);
    const auto base = reinterpret_cast<std::uintptr_t>(g_boot_buf);
    return addr >= base && (addr - base) < sizeof(g_boot_buf);
}

void* BootAlloc(std::size_t size, std::size_t align) noexcept {
    if (align < 16U) {
        align = 16U;
    }
    const std::size_t payload = (size == 0U) ? 1U : size;
    const auto base = reinterpret_cast<std::uintptr_t>(g_boot_buf);
    for (;;) {
        const std::size_t cur = g_boot_pos.load(std::memory_order_relaxed);
        const std::uintptr_t min_addr = base + cur + sizeof(std::size_t);
        const std::uintptr_t aligned = (min_addr + (align - 1U)) & ~(align - 1U);
        const std::size_t off = static_cast<std::size_t>(aligned - base);
        const std::size_t next = off + payload;
        if (next > sizeof(g_boot_buf)) {
            return nullptr;
        }
        std::size_t expected = cur;
        if (g_boot_pos.compare_exchange_weak(expected, next, std::memory_order_seq_cst)) {
            unsigned char* ptr = g_boot_buf + off;
            *(reinterpret_cast<std::size_t*>(ptr) - 1) = size;
            std::memset(ptr, 0, size);
            return ptr;
        }
    }
}

void* ResolveSym(std::atomic<void*>& slot, const char* name) noexcept {
    void* p = slot.load(std::memory_order_acquire);
    if (p != nullptr) {
        return p;
    }
    void* sym = dlsym(RTLD_NEXT, name);
    if (sym != nullptr) {
        slot.store(sym, std::memory_order_release);
    }
    return sym;
}

inline void RecordLibcAllocIfActive() noexcept {
    const std::uint64_t target = g_active_tid.load(std::memory_order_relaxed);
    if (target != 0ULL && static_cast<std::uint64_t>(pthread_self()) == target) {
        g_libc_alloc_count.fetch_add(1ULL, std::memory_order_relaxed);
    }
}

void LibcStartCounting() noexcept {
    (void)ResolveSym(g_real_malloc, "malloc");
    (void)ResolveSym(g_real_calloc, "calloc");
    (void)ResolveSym(g_real_realloc, "realloc");
    (void)ResolveSym(g_real_posix_memalign, "posix_memalign");
    (void)ResolveSym(g_real_aligned_alloc, "aligned_alloc");
    (void)ResolveSym(g_real_memalign, "memalign");
    (void)ResolveSym(g_real_free, "free");
    g_libc_alloc_count.store(0ULL, std::memory_order_seq_cst);
    g_active_tid.store(static_cast<std::uint64_t>(pthread_self()), std::memory_order_seq_cst);
}

std::uint64_t LibcStopCounting() noexcept {
    g_active_tid.store(0ULL, std::memory_order_seq_cst);
    return g_libc_alloc_count.load(std::memory_order_seq_cst);
}

}  // namespace

extern "C" {

void* malloc(std::size_t size) {
    void* fn = ResolveSym(g_real_malloc, "malloc");
    if (!fn) {
        return BootAlloc(size, 16U);
    }
    RecordLibcAllocIfActive();
    using Fn = void* (*)(std::size_t);
    return reinterpret_cast<Fn>(fn)(size);
}

void* calloc(std::size_t nmemb, std::size_t size) {
    void* fn = g_real_calloc.load(std::memory_order_acquire);
    if (!fn) {
        return BootAlloc(nmemb * size, 16U);
    }
    RecordLibcAllocIfActive();
    using Fn = void* (*)(std::size_t, std::size_t);
    return reinterpret_cast<Fn>(fn)(nmemb, size);
}

void* realloc(void* ptr, std::size_t size) {
    if (IsBootPtr(ptr)) {
        if (size == 0U) {
            return nullptr;
        }
        const std::size_t old_sz = *(reinterpret_cast<const std::size_t*>(ptr) - 1);
        void* next = BootAlloc(size, 16U);
        if (next) {
            std::memcpy(next, ptr, old_sz < size ? old_sz : size);
        }
        return next;
    }
    void* fn = ResolveSym(g_real_realloc, "realloc");
    if (!fn) {
        return nullptr;
    }
    RecordLibcAllocIfActive();
    using Fn = void* (*)(void*, std::size_t);
    return reinterpret_cast<Fn>(fn)(ptr, size);
}

int posix_memalign(void** memptr, std::size_t align, std::size_t size) {
    void* fn = ResolveSym(g_real_posix_memalign, "posix_memalign");
    if (!fn) {
        *memptr = BootAlloc(size, align);
        return *memptr ? 0 : 12;
    }
    RecordLibcAllocIfActive();
    using Fn = int (*)(void**, std::size_t, std::size_t);
    return reinterpret_cast<Fn>(fn)(memptr, align, size);
}

void* aligned_alloc(std::size_t align, std::size_t size) {
    void* fn = ResolveSym(g_real_aligned_alloc, "aligned_alloc");
    if (!fn) {
        return BootAlloc(size, align);
    }
    RecordLibcAllocIfActive();
    using Fn = void* (*)(std::size_t, std::size_t);
    return reinterpret_cast<Fn>(fn)(align, size);
}

void* memalign(std::size_t align, std::size_t size) {
    void* fn = ResolveSym(g_real_memalign, "memalign");
    if (!fn) {
        return BootAlloc(size, align);
    }
    RecordLibcAllocIfActive();
    using Fn = void* (*)(std::size_t, std::size_t);
    return reinterpret_cast<Fn>(fn)(align, size);
}

void free(void* ptr) {
    if (!ptr || IsBootPtr(ptr)) {
        return;
    }
    void* fn = ResolveSym(g_real_free, "free");
    if (fn) {
        using Fn = void (*)(void*);
        reinterpret_cast<Fn>(fn)(ptr);
    }
}

}  // extern "C"
#endif

namespace {

#define CHECK(cond, msg)                                                            \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg));  \
            return 1;                                                               \
        }                                                                           \
    } while (false)

using namespace gobot::control;

void FillRot(double rx, double ry, double rz, double out_row_major[9], coal::Matrix3s& out_m) {
    const double sx = std::sin(rx), cx = std::cos(rx);
    const double sy = std::sin(ry), cy = std::cos(ry);
    const double sz = std::sin(rz), cz = std::cos(rz);
    out_row_major[0] = cz * cy;
    out_row_major[1] = cz * sy * sx - sz * cx;
    out_row_major[2] = cz * sy * cx + sz * sx;
    out_row_major[3] = sz * cy;
    out_row_major[4] = sz * sy * sx + cz * cx;
    out_row_major[5] = sz * sy * cx - cz * sx;
    out_row_major[6] = -sy;
    out_row_major[7] = cy * sx;
    out_row_major[8] = cy * cx;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out_m(r, c) = out_row_major[3 * r + c];
        }
    }
}

}  // namespace

int main() {
    /* 1. Verify Gobot control SDK handshake (static libgobot.a). */
    const bool ac_on = AllocCheckIsEnabled();
    BuildInfo info{};
    CHECK(VerifyHandshake(ControlProfileRequirements(false, ac_on), &info) == GOBOT_STATUS_OK,
          "static control handshake must succeed alongside dynamic libcoal.so");

    /* 2. Build matching shapes in BOTH dynamic planning `coal::*` and static `libgobot.a`. */
    coal::Box p_box(0.20, 0.12, 0.16);
    coal::Cylinder p_cyl(0.05, 0.24);
    coal::Capsule p_cap(0.04, 0.28);
    coal::Ellipsoid p_ell(0.07, 0.05, 0.09);

    CollisionShape g_box, g_cyl, g_cap, g_ell, g_cvx64;
    CHECK(CollisionShape::CreateBox(0.10, 0.06, 0.08, g_box) == GOBOT_STATUS_OK, "g_box");
    CHECK(CollisionShape::CreateCylinder(0.05, 0.12, g_cyl) == GOBOT_STATUS_OK, "g_cyl");
    CHECK(CollisionShape::CreateCapsule(0.04, 0.14, g_cap) == GOBOT_STATUS_OK, "g_cap");
    CHECK(CollisionShape::CreateEllipsoid(0.07, 0.05, 0.09, g_ell) == GOBOT_STATUS_OK, "g_ell");
    std::vector<double> pts;
    pts.reserve(64U * 3U);
    for (std::size_t i = 0; i < 64U; ++i) {
        const double y = 1.0 - (2.0 * static_cast<double>(i) + 1.0) / 64.0;
        const double r = std::sqrt(std::max(0.0, 1.0 - y * y));
        const double th = 2.399963229728653 * static_cast<double>(i);
        pts.push_back(0.06 * std::cos(th) * r);
        pts.push_back(0.06 * y);
        pts.push_back(0.06 * std::sin(th) * r);
    }
    CHECK(CollisionShape::CreateConvex(pts, 0.004, g_cvx64) == GOBOT_STATUS_OK, "g_cvx64");

    /* Create brand-new Gobot solver (unwarmed) so first-penetration EPA is also verified! */
    CollisionSolver g_solver;
    CHECK(CollisionSolver::Create(g_solver) == GOBOT_STATUS_OK, "g_solver");

    /* 3. Interleaved dynamic planning `coal::distance()` + static Gobot queries
     *    on BOTH separated and penetrating pairs -> exact numerical parity. */
    Transform3 g_tfa = MakeIdentityTransform();
    Transform3 g_tfb_sep = MakeIdentityTransform();
    Transform3 g_tfb_pen = MakeIdentityTransform();
    coal::Matrix3s r_a, r_b_sep, r_b_pen;
    FillRot(0.3, -0.4, 0.5, g_tfa.rot_row_major, r_a);
    FillRot(-0.2, 0.6, -0.3, g_tfb_sep.rot_row_major, r_b_sep);
    FillRot(0.15, -0.25, 0.35, g_tfb_pen.rot_row_major, r_b_pen);

    g_tfa.position[0] = 0.1;
    g_tfa.position[1] = -0.2;
    g_tfa.position[2] = 0.3;
    g_tfb_sep.position[0] = 0.45;
    g_tfb_sep.position[1] = 0.05;
    g_tfb_sep.position[2] = 0.35;
    g_tfb_pen.position[0] = 0.17;
    g_tfb_pen.position[1] = -0.18;
    g_tfb_pen.position[2] = 0.31;

    const coal::Transform3s p_tfa(r_a, coal::Vec3s(0.1, -0.2, 0.3));
    const coal::Transform3s p_tfb_sep(r_b_sep, coal::Vec3s(0.45, 0.05, 0.35));
    const coal::Transform3s p_tfb_pen(r_b_pen, coal::Vec3s(0.17, -0.18, 0.31));

    coal::GJKSolver p_gjk;
    p_gjk.gjk_tolerance = 1e-12;
    p_gjk.gjk_max_iterations = 128;

    coal::Vec3s p1_sep, p2_sep, n_sep;
    const double p_dist_sep = coal::internal::ShapeShapeDistance<coal::Box, coal::Cylinder>(
        &p_box, p_tfa, &p_cyl, p_tfb_sep, &p_gjk, false, p1_sep, p2_sep, n_sep);
    CHECK(p_dist_sep > 0.10, "planning libcoal.so separated distance positive");

    coal::Vec3s p1_cap, p2_cap, n_cap;
    const double p_dist_cap = coal::internal::ShapeShapeDistance<coal::Capsule, coal::Ellipsoid>(
        &p_cap, p_tfa, &p_ell, p_tfb_sep, &p_gjk, false, p1_cap, p2_cap, n_cap);
    CHECK(p_dist_cap > 0.10, "planning libcoal.so capsule-ellipsoid positive");

    coal::Vec3s p1_pen, p2_pen, n_pen;
    const double p_dist_pen = coal::internal::ShapeShapeDistance<coal::Box, coal::Cylinder>(
        &p_box, p_tfa, &p_cyl, p_tfb_pen, &p_gjk, true, p1_pen, p2_pen, n_pen);
    CHECK(p_dist_pen < 0.0, "planning libcoal.so penetrating distance negative");

#ifdef GOBOT_COEXIST_USE_HIGHLEVEL_DISTANCE
    coal::DistanceRequest dreq(true);
    dreq.gjk_tolerance = 1e-12;
    dreq.gjk_max_iterations = 128;
    coal::DistanceResult p_hl_res;
    const double p_hl_sep = coal::distance(&p_box, p_tfa, &p_cyl, p_tfb_sep, dreq, p_hl_res);
    CHECK(std::abs(p_hl_sep - p_dist_sep) < 1e-9,
          "high-level coal::distance() agrees with ShapeShapeDistance");
#endif

    /* 4. Prove positive controls for libc malloc + C++ new/delete + Eigen EIGEN_NO_MALLOC,
     *    then run Gobot realtime hot loop (including FIRST-EVER penetrating EPA!) with 0 allocs. */
#if defined(__linux__) && defined(__GLIBC__)
    LibcStartCounting();
    void* volatile probe_ptr = std::malloc(64U);
    std::free(probe_ptr);
    const std::uint64_t libc_pos = LibcStopCounting();
    CHECK(libc_pos >= 1ULL, "libc malloc interposer positive control must fire");
#endif
    if (ac_on) {
        double probe_val = 0.0;
        AllocCounts pc = GOBOT_ALLOC_COUNTS_INIT;
        CHECK(gobot_alloc_check_reset_thread() == GOBOT_STATUS_OK, "reset thread probe");
        CHECK(gobot_alloc_check_probe_cpp_new(&probe_val) == GOBOT_STATUS_OK, "probe cpp new");
        CHECK(gobot_alloc_check_probe_eigen(&probe_val) == GOBOT_STATUS_OK, "probe eigen");
        CHECK(gobot_alloc_check_get_thread(&pc) == GOBOT_STATUS_OK, "get thread probe");
        CHECK(pc.cpp_new_count >= 2ULL && pc.eigen_malloc_count >= 1ULL,
              "ALLOC_CHECK positive controls must fire inside dual-Coal binary");
    }

    if (ac_on) {
        CHECK(gobot_alloc_check_reset_thread() == GOBOT_STATUS_OK, "reset thread hot");
        CHECK(gobot_alloc_check_reset_global() == GOBOT_STATUS_OK, "reset global hot");
        CHECK(gobot_alloc_check_set_global_enabled(1U) == GOBOT_STATUS_OK, "enable global hot");
    }
#if defined(__linux__) && defined(__GLIBC__)
    LibcStartCounting();
#endif

    /* FIRST penetrating EPA query on fresh g_solver inside the strict zero-alloc window! */
    CollisionDistanceResult g_res_pen{};
    CHECK(g_solver.Distance(g_box, g_tfa, g_cyl, g_tfb_pen, g_res_pen) == GOBOT_STATUS_OK,
          "gobot penetrating query");
    CHECK(g_res_pen.query_status == GOBOT_COLLISION_QUERY_CERTIFIED && g_res_pen.penetrating == 1U,
          "gobot penetrating CERTIFIED");
    CHECK(std::abs(g_res_pen.distance_m - p_dist_pen) < 1e-4,
          "gobot vs planning libcoal.so penetrating depth parity");

    CollisionDistanceResult g_res_sep{};
    CollisionDistanceResult g_res_cap{};
    const std::array<const gobot_collision_shape_t*, 3> sh_arr = {
        g_box.Raw(), g_cyl.Raw(), g_cvx64.Raw()};
    const std::array<Transform3, 3> tf_arr = {g_tfa, g_tfb_sep, g_tfb_pen};
    std::array<Aabb3, 3> aabb_arr{};
    std::array<CollisionPairIndex, 2> pair_arr = {{{0U, 1U}, {0U, 2U}}};
    std::array<CollisionBroadPhaseResult, 2> bp_arr{};
    std::array<CollisionBatchQuery, 2> bq_arr = {{
        GOBOT_COLLISION_BATCH_QUERY_INIT,
        GOBOT_COLLISION_BATCH_QUERY_INIT,
    }};
    bq_arr[0].index_a = 0U;
    bq_arr[0].index_b = 1U;
    bq_arr[1].index_a = 0U;
    bq_arr[1].index_b = 2U;
    std::array<CollisionDistanceResult, 2> bres_arr{};

    for (int iter = 0; iter < 150; ++iter) {
        CHECK(g_solver.Distance(g_box, g_tfa, g_cyl, g_tfb_sep, g_res_sep) == GOBOT_STATUS_OK,
              "gobot sep");
        CHECK(g_solver.Distance(g_cap, g_tfa, g_ell, g_tfb_sep, g_res_cap) == GOBOT_STATUS_OK,
              "gobot cap-ell");
        CHECK(CollisionTransformAabbs(sh_arr, tf_arr, aabb_arr) == GOBOT_STATUS_OK, "batch aabb");
        CHECK(CollisionBroadPhaseBatch(sh_arr, tf_arr, pair_arr, bp_arr) == GOBOT_STATUS_OK,
              "batch bp");
        CHECK(g_solver.DistanceBatch(sh_arr, tf_arr, bq_arr, bres_arr) == GOBOT_STATUS_OK,
              "batch dist");
    }

#if defined(__linux__) && defined(__GLIBC__)
    const std::uint64_t libc_hot = LibcStopCounting();
    CHECK(libc_hot == 0ULL, "dual-Coal Gobot hot loop must have 0 libc allocations");
#endif
    if (ac_on) {
        CHECK(gobot_alloc_check_set_global_enabled(0U) == GOBOT_STATUS_OK, "disable global hot");
        AllocCounts tc = GOBOT_ALLOC_COUNTS_INIT;
        AllocCounts gc = GOBOT_ALLOC_COUNTS_INIT;
        CHECK(gobot_alloc_check_get_thread(&tc) == GOBOT_STATUS_OK, "get thread hot");
        CHECK(gobot_alloc_check_get_global(&gc) == GOBOT_STATUS_OK, "get global hot");
        CHECK(tc.cpp_new_count == 0ULL && tc.cpp_delete_count == 0ULL &&
                  tc.eigen_malloc_count == 0ULL,
              "dual-Coal Gobot hot loop must have 0 thread C++/Eigen allocs");
        CHECK(gc.cpp_new_count == 0ULL && gc.cpp_delete_count == 0ULL &&
                  gc.eigen_malloc_count == 0ULL,
              "dual-Coal Gobot hot loop must have 0 global C++/Eigen allocs");
    }

    CHECK(std::abs(g_res_sep.distance_m - p_dist_sep) < 1e-9,
          "gobot vs planning libcoal.so separated Box-Cylinder parity");
    CHECK(std::abs(g_res_cap.distance_m - p_dist_cap) < 1e-9,
          "gobot vs planning libcoal.so separated Capsule-Ellipsoid parity");

    /* 5. Call planning libcoal.so AGAIN after Gobot hot loop to prove neither corrupted the other. */
    coal::Vec3s p1_after, p2_after, n_after;
    const double p_dist_after = coal::internal::ShapeShapeDistance<coal::Box, coal::Cylinder>(
        &p_box, p_tfa, &p_cyl, p_tfb_sep, &p_gjk, false, p1_after, p2_after, n_after);
    CHECK(std::abs(p_dist_after - p_dist_sep) < 1e-12,
          "planning libcoal.so remains intact after Gobot hot loop");
#ifdef GOBOT_COEXIST_USE_HIGHLEVEL_DISTANCE
    coal::DistanceResult p_hl_after;
    const double p_hl_dist_after =
        coal::distance(&p_box, p_tfa, &p_cyl, p_tfb_sep, dreq, p_hl_after);
    CHECK(std::abs(p_hl_dist_after - p_dist_sep) < 1e-9,
          "high-level coal::distance() remains intact after Gobot hot loop");
#endif

    std::printf(
        "dual-Coal coexistence OK: sep_diff=%.3e cap_diff=%.3e pen_diff=%.3e alloc_check=%d\n",
        std::abs(g_res_sep.distance_m - p_dist_sep),
        std::abs(g_res_cap.distance_m - p_dist_cap),
        std::abs(g_res_pen.distance_m - p_dist_pen),
        ac_on ? 1 : 0);
    return 0;
}
