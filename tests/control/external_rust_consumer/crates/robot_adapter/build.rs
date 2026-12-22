use std::env;

fn main() {
    println!("cargo:rerun-if-env-changed=DEP_GOBOT_LIB_DIR");
    println!("cargo:rerun-if-env-changed=DEP_GOBOT_LINK_MODE");

    if env::var("DEP_GOBOT_LINK_MODE").as_deref() == Ok("shared") {
        let lib_dir = env::var("DEP_GOBOT_LIB_DIR")
            .expect("gobot shared mode must provide DEP_GOBOT_LIB_DIR via links = \"gobot\"");
        let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
        if target_os == "linux" {
            // Guard #1 (ADR 0062 §2): pin explicit DT_RPATH so ambient LD_LIBRARY_PATH
            // cannot hijack libgobot.so.
            println!("cargo:rustc-link-arg=-Wl,--disable-new-dtags,-rpath,{lib_dir}");
        } else if target_os == "macos" {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir}");
        }
    }
}
