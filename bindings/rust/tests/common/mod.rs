#![cfg(feature = "scene-manifest")]

use std::env::VarError;
use std::path::PathBuf;

/// Pure resolution logic for `GOBOT_TEST_SCENE_BUNDLE` and
/// `GOBOT_TEST_SCENE_BUNDLE_REQUIRED`, unifying required, optional, empty,
/// non-existent, and non-directory handling across all Rust integration tests.
pub fn resolve_live_scene_bundle_path_from(
    bundle_var: Result<String, VarError>,
    required_var: Result<String, VarError>,
) -> Result<Option<PathBuf>, String> {
    let required = match required_var {
        Ok(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "false" | "no" | "off" => false,
            "1" | "true" | "yes" | "on" => true,
            other => {
                return Err(format!(
                    "invalid GOBOT_TEST_SCENE_BUNDLE_REQUIRED value '{}'; expected 0/1/true/false/yes/no/on/off",
                    other
                ));
            }
        },
        Err(VarError::NotPresent) => false,
        Err(VarError::NotUnicode(_)) => {
            return Err("GOBOT_TEST_SCENE_BUNDLE_REQUIRED is not valid UTF-8".to_string());
        }
    };

    let raw_path = match bundle_var {
        Ok(p) => {
            let trimmed = p.trim();
            if trimmed.is_empty() {
                return Err(
                    "GOBOT_TEST_SCENE_BUNDLE is set but empty; pass a valid exported bundle directory"
                        .to_string(),
                );
            }
            trimmed.to_string()
        }
        Err(VarError::NotPresent) if required => {
            return Err(
                "GOBOT_TEST_SCENE_BUNDLE_REQUIRED is enabled, but GOBOT_TEST_SCENE_BUNDLE is not set"
                    .to_string(),
            );
        }
        Err(VarError::NotPresent) => return Ok(None),
        Err(VarError::NotUnicode(_)) => {
            return Err("GOBOT_TEST_SCENE_BUNDLE is not valid UTF-8".to_string());
        }
    };

    let path = PathBuf::from(&raw_path);
    if !path.exists() {
        return Err(format!(
            "GOBOT_TEST_SCENE_BUNDLE points to a non-existent path: {}",
            path.display()
        ));
    }
    if !path.is_dir() {
        return Err(format!(
            "GOBOT_TEST_SCENE_BUNDLE must point to a bundle directory, got non-directory path: {}",
            path.display()
        ));
    }
    Ok(Some(path))
}

/// Resolves the live exported scene bundle path from process environment variables.
/// Panics (failing the test loudly) on misconfiguration, missing required path,
/// empty path, or non-existent/non-directory path; returns `None` only when
/// optional and unset.
pub fn resolve_live_scene_bundle_path() -> Option<PathBuf> {
    resolve_live_scene_bundle_path_from(
        std::env::var("GOBOT_TEST_SCENE_BUNDLE"),
        std::env::var("GOBOT_TEST_SCENE_BUNDLE_REQUIRED"),
    )
    .unwrap_or_else(|err| panic!("{}", err))
}
