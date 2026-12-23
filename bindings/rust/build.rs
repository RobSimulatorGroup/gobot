use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

const FORBIDDEN_LIBS: &[&str] = &[
    "libpython",
    "python3",
    "libcuda",
    "libcudart",
    "libmujoco",
    "libegl",
    "libgl.",
    "libopengl",
    "libsdl",
    "libgobot_editor_runtime",
    "libcoal",
    "libassimp",
    "libusd",
    "libtbb",
    "librttr",
    "libimgui",
];

const REQUIRED_ABI_SYMBOLS: &[&str] = &[
    "gobot_abi_version",
    "gobot_abi_minor_version",
    "gobot_build_features_mask",
    "gobot_verify_handshake",
    "gobot_verify_fp_environment",
    "gobot_qp_validate",
    "gobot_qp_evaluate_kkt",
    "gobot_qp_kkt_satisfies_optimal",
    "gobot_qp_verify_farkas",
    "gobot_qp_solver_create",
    "gobot_qp_solver_destroy",
    "gobot_qp_solver_reset",
    "gobot_qp_solver_capacity",
    "gobot_qp_solver_solve",
    "gobot_alloc_check_is_enabled",
    "gobot_collision_shape_create_sphere",
    "gobot_collision_shape_create_convex",
    "gobot_collision_shape_destroy",
    "gobot_collision_solver_create",
    "gobot_collision_solver_destroy",
    "gobot_collision_transform_aabbs",
    "gobot_collision_broad_phase_batch",
    "gobot_collision_broad_phase_workspace_create",
    "gobot_collision_broad_phase_workspace_destroy",
    "gobot_collision_broad_phase_workspace_capacity",
    "gobot_collision_broad_phase_batch_with_workspace",
    "gobot_collision_distance",
    "gobot_collision_distance_batch",
    "gobot_collision_prepare_witness_context",
    "gobot_collision_witness_slopes_batch",
];

fn emit_rerun_tree(path: &Path) {
    println!("cargo:rerun-if-changed={}", path.display());
    if path.is_dir() {
        let mut entries: Vec<PathBuf> = fs::read_dir(path)
            .unwrap_or_else(|e| panic!("failed to read directory {}: {e}", path.display()))
            .map(|entry| entry.expect("read_dir entry").path())
            .collect();
        entries.sort();
        for entry in entries {
            emit_rerun_tree(&entry);
        }
    }
}

fn run_checked(cmd: &mut Command, context: &str) -> String {
    let output = cmd
        .output()
        .unwrap_or_else(|e| panic!("{context}: failed to spawn {:?}: {e}", cmd.get_program()));
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    if !output.status.success() {
        panic!(
            "{context} failed (exit {:?}):\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
            output.status.code()
        );
    }
    stdout
}

fn resolve_link_shared() -> bool {
    let feature_shared = env::var_os("CARGO_FEATURE_SHARED").is_some();
    let env_shared = match env::var("GOBOT_LINK_SHARED") {
        Ok(raw) => match raw.trim() {
            "1" => Some(true),
            "0" => Some(false),
            other => panic!("GOBOT_LINK_SHARED must be '0' or '1', got {other:?}"),
        },
        Err(env::VarError::NotPresent) => None,
        Err(e) => panic!("invalid UTF-8 in GOBOT_LINK_SHARED: {e}"),
    };

    if feature_shared && env_shared == Some(false) {
        panic!(
            "Conflicting link-mode configuration: Cargo feature `shared` is enabled while \
             GOBOT_LINK_SHARED=0."
        );
    }
    feature_shared || env_shared.unwrap_or(false)
}

fn resolve_alloc_check() -> bool {
    let feature_ac = env::var_os("CARGO_FEATURE_ALLOC_CHECK").is_some();
    let env_ac = match env::var("GOBOT_ALLOC_CHECK") {
        Ok(raw) => match raw.trim() {
            "1" => Some(true),
            "0" => Some(false),
            other => panic!("GOBOT_ALLOC_CHECK must be '0' or '1', got {other:?}"),
        },
        Err(env::VarError::NotPresent) => None,
        Err(e) => panic!("invalid UTF-8 in GOBOT_ALLOC_CHECK: {e}"),
    };

    if feature_ac && env_ac == Some(false) {
        panic!(
            "Conflicting alloc-check configuration: Cargo feature `alloc-check` is enabled while \
             GOBOT_ALLOC_CHECK=0."
        );
    }
    feature_ac || env_ac.unwrap_or(false)
}

fn find_lib_dir_under_install(install_dir: &Path) -> PathBuf {
    for candidate in ["lib", "lib64"] {
        let dir = install_dir.join(candidate);
        if dir.is_dir() {
            return dir;
        }
    }
    panic!(
        "CMake install did not produce lib/ or lib64/ under {}",
        install_dir.display()
    );
}

fn find_shared_artifact(lib_dir: &Path, target_os: &str) -> PathBuf {
    let link_name = if target_os == "macos" {
        lib_dir.join("libgobot.dylib")
    } else {
        lib_dir.join("libgobot.so")
    };
    if !link_name.exists() {
        panic!(
            "Shared link mode requested, but {} was not found in {}",
            link_name.file_name().unwrap().to_string_lossy(),
            lib_dir.display()
        );
    }
    fs::canonicalize(&link_name)
        .unwrap_or_else(|e| panic!("failed to canonicalize {}: {e}", link_name.display()))
}

fn audit_shared_library(shared_lib: &Path, target_os: &str) {
    if target_os == "linux" {
        // Guard #2 (ADR 0062 §2): reject forbidden DT_NEEDED dependencies before linking.
        let dyn_out = run_checked(
            Command::new("readelf").args(["-d", &shared_lib.to_string_lossy()]),
            "readelf -d dynamic dependency audit",
        );
        for line in dyn_out.lines() {
            if !line.contains("(NEEDED)") {
                continue;
            }
            if let Some(start) = line.find('[') {
                if let Some(end) = line[start + 1..].find(']') {
                    let lib = &line[start + 1..start + 1 + end];
                    let low = lib.to_ascii_lowercase();
                    for bad in FORBIDDEN_LIBS {
                        if low.contains(bad) {
                            panic!(
                                "Gobot control SDK pre-link audit REJECTED {}: forbidden DT_NEEDED \
                                 library '{lib}' (matched '{bad}'). Only control-profile libgobot \
                                 is permitted (ADR 0062 §2).",
                                shared_lib.display()
                            );
                        }
                    }
                }
            }
        }

        // Guard against crtfastmath.o / set_fast_math constructor contamination.
        let sym_out = run_checked(
            Command::new("readelf").args(["-sW", &shared_lib.to_string_lossy()]),
            "readelf -sW symbol audit",
        );
        if sym_out.contains("set_fast_math") || sym_out.contains("crtfastmath") {
            panic!(
                "Gobot control SDK pre-link audit REJECTED {}: detected crtfastmath / \
                 set_fast_math FTZ/DAZ contamination.",
                shared_lib.display()
            );
        }

        // Verify required C ABI symbols exist and no Eigen/ProxSuite internals leaked.
        let exported = run_checked(
            Command::new("nm").args(["-D", "--defined-only", &shared_lib.to_string_lossy()]),
            "nm -D exported symbol audit",
        );
        let mut names = Vec::new();
        for line in exported.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 3 && matches!(parts[1], "T" | "W" | "D" | "R" | "B") {
                names.push(parts[2]);
            }
        }
        for required in REQUIRED_ABI_SYMBOLS {
            if !names.contains(required) {
                panic!(
                    "Gobot control SDK pre-link audit REJECTED {}: missing required C ABI symbol '{required}'.",
                    shared_lib.display()
                );
            }
        }
        for name in &names {
            if *name == "gobot_alloc_check_probe_eigen" {
                continue;
            }
            let low = name.to_ascii_lowercase();
            if low.contains("eigen")
                || low.contains("proxsuite")
                || low.contains("proxqp")
                || low.contains("coal")
                || low.contains("fcl")
            {
                panic!(
                    "Gobot control SDK pre-link audit REJECTED {}: leaked internal Eigen/ProxSuite/Coal symbol '{name}'.",
                    shared_lib.display()
                );
            }
        }
    } else if target_os == "macos" {
        let otool_out = run_checked(
            Command::new("otool").args(["-L", &shared_lib.to_string_lossy()]),
            "otool -L dynamic dependency audit",
        );
        for line in otool_out.lines().skip(1) {
            let lib = line.split_whitespace().next().unwrap_or("");
            if lib.starts_with("@rpath/libgobot") {
                continue;
            }
            let low = lib.to_ascii_lowercase();
            for bad in FORBIDDEN_LIBS {
                if low.contains(bad) {
                    panic!(
                        "Gobot control SDK pre-link audit REJECTED {}: forbidden dylib dependency '{lib}'.",
                        shared_lib.display()
                    );
                }
            }
        }
        let all_syms = run_checked(Command::new("nm").arg(shared_lib), "nm symbol audit");
        if all_syms.contains("set_fast_math") || all_syms.contains("crtfastmath") {
            panic!(
                "Gobot control SDK pre-link audit REJECTED {}: detected crtfastmath / set_fast_math.",
                shared_lib.display()
            );
        }
    }
}

fn audit_static_library(static_lib: &Path, target_os: &str) {
    if matches!(target_os, "linux" | "macos") {
        let nm_out = run_checked(
            Command::new("nm").arg(static_lib),
            "nm static library audit",
        );
        if nm_out.contains("set_fast_math") || nm_out.contains("crtfastmath") {
            panic!(
                "Gobot control SDK pre-link audit REJECTED {}: detected crtfastmath / set_fast_math.",
                static_lib.display()
            );
        }
        // Static archive ODR guard (M1.4 Option B): vendored real-time Coal MUST
        // live strictly in `gobot_coal_rt` and never define `namespace coal` or
        // `hpp::fcl` symbols that could collide with planning `libcoal.so`.
        for line in nm_out.lines() {
            if line.contains("4coal")
                && !line.contains("13gobot_coal_rt")
                && (line.contains("_ZN4coal")
                    || line.contains("_ZNK4coal")
                    || line.contains("_ZTVN4coal")
                    || line.contains("_ZTIN4coal")
                    || line.contains("_ZTSN4coal"))
            {
                panic!(
                    "Gobot control SDK pre-link audit REJECTED {}: leaked un-isolated `namespace coal` symbol in static archive: {line}",
                    static_lib.display()
                );
            }
            if line.contains("3hpp3fcl") {
                panic!(
                    "Gobot control SDK pre-link audit REJECTED {}: leaked `hpp::fcl` symbol in static archive: {line}",
                    static_lib.display()
                );
            }
        }
        for required in REQUIRED_ABI_SYMBOLS {
            if !nm_out.contains(required) {
                panic!(
                    "Gobot control SDK pre-link audit REJECTED {}: missing required C ABI symbol '{required}'.",
                    static_lib.display()
                );
            }
        }
    }
}

fn build_from_source(
    manifest_dir: &Path,
    out_dir: &Path,
    is_shared: bool,
    alloc_check: bool,
) -> PathBuf {
    let repo_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .unwrap_or_else(|| {
            panic!(
                "Expected gobot Rust crate at <gobot-root>/bindings/rust, got {}",
                manifest_dir.display()
            )
        });

    let cmakelists = repo_root.join("CMakeLists.txt");
    let control_cmake = repo_root.join("cmake").join("GobotControlProfile.cmake");
    if !cmakelists.is_file() || !control_cmake.is_file() {
        panic!(
            "Cannot locate Gobot CMake root at {} (missing CMakeLists.txt or cmake/GobotControlProfile.cmake). \
             Either build inside a Gobot checkout or set GOBOT_LIB_DIR to a prebuilt control SDK library directory.",
            repo_root.display()
        );
    }

    emit_rerun_tree(&cmakelists);
    emit_rerun_tree(&control_cmake);
    emit_rerun_tree(&repo_root.join("cmake").join("GobotConfig.cmake.in"));
    emit_rerun_tree(&repo_root.join("cmake").join("gobot_control.version"));
    emit_rerun_tree(&repo_root.join("include").join("gobot").join("control"));
    emit_rerun_tree(&repo_root.join("src").join("gobot").join("control"));
    emit_rerun_tree(
        &repo_root
            .join("3rdparty")
            .join("eigen")
            .join("PROVENANCE.md"),
    );
    emit_rerun_tree(
        &repo_root
            .join("3rdparty")
            .join("proxsuite")
            .join("PROVENANCE.md"),
    );
    emit_rerun_tree(&repo_root.join("3rdparty").join("proxsuite").join("include"));
    emit_rerun_tree(
        &repo_root
            .join("3rdparty")
            .join("coal_rt")
            .join("PROVENANCE.md"),
    );
    emit_rerun_tree(&repo_root.join("3rdparty").join("coal_rt").join("include"));
    emit_rerun_tree(&repo_root.join("3rdparty").join("coal_rt").join("src"));
    emit_rerun_tree(&repo_root.join("LICENSE"));

    let cmake_bin = env::var("GOBOT_CMAKE").unwrap_or_else(|_| "cmake".to_string());
    let build_type = env::var("GOBOT_CMAKE_BUILD_TYPE").unwrap_or_else(|_| {
        if env::var("PROFILE").as_deref() == Ok("release") {
            "Release".to_string()
        } else {
            "Debug".to_string()
        }
    });

    let mode_tag = match (is_shared, alloc_check) {
        (false, false) => "static",
        (true, false) => "shared",
        (false, true) => "static-alloc-check",
        (true, true) => "shared-alloc-check",
    };
    let build_dir = out_dir.join(format!("gobot-cmake-build-{mode_tag}"));
    let install_dir = out_dir.join(format!("gobot-cmake-install-{mode_tag}"));

    let mut cfg = Command::new(&cmake_bin);
    cfg.arg("-S")
        .arg(repo_root)
        .arg("-B")
        .arg(&build_dir)
        .arg(format!("-DCMAKE_BUILD_TYPE={build_type}"))
        .arg("-DGOB_BUILD_PROFILE=control")
        .arg("-DGOB_BUILD_TESTS=OFF")
        .arg(format!(
            "-DGOB_CONTROL_BUILD_SHARED={}",
            if is_shared { "ON" } else { "OFF" }
        ))
        .arg(format!(
            "-DGOB_CONTROL_ALLOC_CHECK={}",
            if alloc_check { "ON" } else { "OFF" }
        ));

    if let Ok(generator) = env::var("GOBOT_CMAKE_GENERATOR") {
        if !generator.trim().is_empty() {
            cfg.arg("-G").arg(generator);
        }
    } else if Command::new("ninja")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        cfg.arg("-G").arg("Ninja");
    }

    run_checked(&mut cfg, "CMake configure (GOB_BUILD_PROFILE=control)");

    let mut build_cmd = Command::new(&cmake_bin);
    build_cmd
        .arg("--build")
        .arg(&build_dir)
        .arg("--target")
        .arg("gobot")
        .arg("--parallel");
    run_checked(&mut build_cmd, "CMake build (target gobot)");

    let mut install_cmd = Command::new(&cmake_bin);
    install_cmd
        .arg("--install")
        .arg(&build_dir)
        .arg("--prefix")
        .arg(&install_dir);
    run_checked(&mut install_cmd, "CMake install (gobot control SDK)");

    find_lib_dir_under_install(&install_dir)
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(gobot_link_static)");
    println!("cargo:rustc-check-cfg=cfg(gobot_link_shared)");
    println!("cargo:rustc-check-cfg=cfg(gobot_alloc_check)");

    for var in [
        "GOBOT_LIB_DIR",
        "GOBOT_LINK_SHARED",
        "GOBOT_ALLOC_CHECK",
        "GOBOT_CMAKE",
        "GOBOT_CMAKE_GENERATOR",
        "GOBOT_CMAKE_BUILD_TYPE",
        "CMAKE_BUILD_PARALLEL_LEVEL",
        "CXXFLAGS",
        "CFLAGS",
        "LDFLAGS",
        "CC",
        "CXX",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let is_shared = resolve_link_shared();
    let alloc_check = resolve_alloc_check();

    if alloc_check {
        println!("cargo:rustc-cfg=gobot_alloc_check");
        println!("cargo:alloc_check=1");
    } else {
        println!("cargo:alloc_check=0");
    }

    let lib_dir = if let Some(raw_dir) = env::var_os("GOBOT_LIB_DIR") {
        let dir = PathBuf::from(raw_dir);
        if !dir.is_dir() {
            panic!(
                "GOBOT_LIB_DIR={} does not exist or is not a directory",
                dir.display()
            );
        }
        dir
    } else {
        build_from_source(&manifest_dir, &out_dir, is_shared, alloc_check)
    };

    let canonical_lib_dir = fs::canonicalize(&lib_dir)
        .unwrap_or_else(|e| panic!("failed to canonicalize {}: {e}", lib_dir.display()));

    if is_shared {
        let shared_artifact = find_shared_artifact(&canonical_lib_dir, &target_os);
        println!("cargo:rerun-if-changed={}", shared_artifact.display());
        audit_shared_library(&shared_artifact, &target_os);

        println!(
            "cargo:rustc-link-search=native={}",
            canonical_lib_dir.display()
        );
        println!("cargo:rustc-link-lib=dylib=gobot");
        println!("cargo:rustc-cfg=gobot_link_shared");
        println!("cargo:lib_dir={}", canonical_lib_dir.display());
        println!("cargo:link_mode=shared");
        if target_os == "linux" {
            // Pin DT_RPATH (via --disable-new-dtags) so ambient LD_LIBRARY_PATH cannot
            // hijack libgobot.so for gobot's own tests; downstream binaries can also read
            // DEP_GOBOT_LIB_DIR to pin their binary RPATH (ADR 0062 §2).
            println!(
                "cargo:rustc-link-arg=-Wl,--disable-new-dtags,-rpath,{}",
                canonical_lib_dir.display()
            );
        } else if target_os == "macos" {
            println!(
                "cargo:rustc-link-arg=-Wl,-rpath,{}",
                canonical_lib_dir.display()
            );
        }
    } else {
        let static_artifact = canonical_lib_dir.join("libgobot.a");
        if !static_artifact.is_file() {
            panic!(
                "Static link mode requested, but {} was not found",
                static_artifact.display()
            );
        }
        println!("cargo:rerun-if-changed={}", static_artifact.display());
        audit_static_library(&static_artifact, &target_os);

        println!(
            "cargo:rustc-link-search=native={}",
            canonical_lib_dir.display()
        );
        println!("cargo:rustc-link-lib=static=gobot");
        println!("cargo:rustc-cfg=gobot_link_static");
        println!("cargo:lib_dir={}", canonical_lib_dir.display());
        println!("cargo:link_mode=static");
        if target_os == "linux" {
            println!("cargo:rustc-link-lib=dylib=stdc++");
            println!("cargo:rustc-link-lib=dylib=m");
        } else if target_os == "macos" {
            println!("cargo:rustc-link-lib=dylib=c++");
        }
    }
}
