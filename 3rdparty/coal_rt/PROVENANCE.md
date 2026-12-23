# Vendored Real-Time Coal Narrowphase Subset (`3rdparty/coal_rt/`)

- Upstream repository: https://github.com/coal-library/coal (via Gobot fork https://github.com/RobSimulatorGroup/coal)
- Baseline version: `v3.0.4` (commit `02160aed911056a534f71f8c373aa374b8a774ce`)
- License: BSD-3-Clause (see `LICENSE` in this directory)
- Contents: Curated 32-`.cpp` narrowphase/shape/distance/BV/BVH core subset (87 upstream files + `PROVENANCE.md`, closed under `-Wl,--no-undefined`), requiring zero Git submodules, zero Boost, zero Assimp, zero OctoMap, and zero Qhull.
- Namespace isolation (M1.4): Compiled privately in `gobot_vendored_coal` and `src/gobot/control/collision_coal.cpp` with `-Dcoal=gobot_coal_rt` (and empty `COAL_DLLAPI` + hidden visibility), so static `libgobot.a` and dynamic `libgobot.so` never export or collide with planning `namespace coal` (`libcoal.so`) in the same process.
- Upstream Boost removal inherited from `02160aed`:
  - `include/coal/data_types.h`, `include/coal/BV/RSS.h`, `include/coal/shape/geometric_shapes.h`, `include/coal/shape/geometric_shape_to_BVH_model.h` use `coal::constants::pi` instead of `<boost/math/constants/constants.hpp>`.
- Local real-time zero-allocation & numerical robustness patches (4 files):
  1. `include/coal/fwd.hh` (`COAL_ASSERT`):
     - Removed dead `COAL_UNUSED_VARIABLE(exception(message))` in the non-exception branch so `COAL_ASSERT` never constructs temporary `std::logic_error`/`std::string` heap allocations under `-DNDEBUG` or `ALLOC_CHECK=ON`.
  2. `src/narrowphase/minkowski_difference.cpp` (`set<true>` / `set<false>`):
     - Added `&& convex->neighbors != nullptr` before resizing `data[i].visited` so neighborless point-cloud convexes with `> 32` vertices stay on the zero-allocation linear support path without null dereference or `std::vector<bool>` heap allocation.
  3. `src/narrowphase/gjk.cpp` (`GJK::evaluate`, `originToSegment`, `originToTriangle`, `EPA::findClosestFace`, `EPA::evaluate`):
     - Guarded zero/non-finite simplex denominators (`ab2`, `abc2`) and non-finite `rl` so collinear/degenerate simplices cleanly set `GJK::Failed` instead of dividing by zero or propagating garbage.
     - Made `EPA::findClosestFace()` return `nullptr` when all faces are ignored/infinite (`DBL_MAX`), and made `EPA::evaluate()` return `EPA::Status::InvalidHull` fail-closed instead of dereferencing an ignored/null face.
  4. `include/coal/narrowphase/narrowphase.h` (`GJKSolver::shapeDistance`):
     - Guarded `GJK::Failed` witness extraction so non-finite or near-zero `gjk.ray` outputs explicit sentinel `NaN` geometry rather than uninitialized/singular witness points.
- Header dependency: pinned vendored Eigen `3.4.0` under `../eigen/` (`EIGEN_MPL2_ONLY`; see `../eigen/PROVENANCE.md`).
