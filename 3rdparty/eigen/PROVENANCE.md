# Vendored Eigen Headers (Curated MPL-2.0 / BSD-Only)

- **Upstream repository**: https://gitlab.com/libeigen/eigen
- **Release tag**: `3.4.0`
- **Commit SHA**: `3147391d946bb4b6c68edd901f2add6ac1f31f8c`
- **License manifest**: Curated MPL-2.0 (`COPYING.MPL2`) and permissive BSD-3-Clause (`COPYING.BSD`) subset from upstream release `3.4.0` (see upstream `COPYING.README`).
- **Curated LGPL exclusions**:
  - Excluded `unsupported/Eigen/src/IterativeSolvers/ConstrainedConjGrad.h`
  - Excluded `unsupported/Eigen/src/IterativeSolvers/IterationController.h`
  - Excluded `COPYING.LGPL`
  - `cmake/GobotControlProfile.cmake` enforces `EIGEN_MPL2_ONLY` and fails configuration if any excluded LGPL-2.1 file is present.
- **Contents**: Unmodified `Eigen/` header tree plus `unsupported/Eigen/IterativeSolvers` and the MPL-2.0/BSD headers under `unsupported/Eigen/src/IterativeSolvers/` (without upstream `CMakeLists.txt` files), plus `COPYING.MPL2`, `COPYING.BSD`, and `COPYING.README`.
- **Local patches**: None (0).
- **Why vendored**: Pins the exact Eigen `3.4.0` version validated for deterministic `f64` control and upcoming ProxQP / Coal numerical backends across Linux (GCC/Clang), macOS (Apple Clang, where Homebrew ships Eigen `5.0.x`), and submodule-free standalone SDK builds with zero external system Eigen fallback.
