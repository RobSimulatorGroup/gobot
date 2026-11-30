# Upstream TOPP-RA C++ Core

- **Repository**: https://github.com/hungpham2511/toppra
- **Pinned Commit**: `8a2a9252` (v0.6.11)
- **License**: MIT (see [`LICENSE`](LICENSE))
- **Included Subset**: Pure C++ core (`cpp/src/toppra/`) using Eigen and the built-in 2D Seidel LP solver (`algorithm`, `constraint/linear_joint_{velocity,acceleration}`, `geometric_path`, `parametrizer`, `solver/seidel`).
- **Excluded Optional Integrations**: Python bindings, Pinocchio dynamics constraints, GLPK (GPL), and qpOASES wrappers.
