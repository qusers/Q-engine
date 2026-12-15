//! Location of the regenerated Q reference fixtures (`reference/system/`).
//!
//! Fixtures are not committed; they are rebuilt from the patched reference
//! qdyn (see `reference/PROVENANCE.md`). Tests that need them call
//! [`fixture`], which panics with the regeneration command when absent.

use std::path::{Path, PathBuf};

/// Repository root, derived from this crate's manifest directory.
pub fn repository_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Base directory for regenerated Q reference fixtures.
///
/// Checks `RUSTFEP_REFERENCE`, then `Q_FIXTURES_DIR`, before falling back to
/// `<repo>/reference/system`.
pub fn fixtures_root() -> PathBuf {
    for var in ["RUSTFEP_REFERENCE", "Q_FIXTURES_DIR"] {
        if let Some(dir) = std::env::var_os(var)
            && !dir.is_empty()
        {
            return PathBuf::from(dir);
        }
    }
    repository_root().join("reference/system")
}

/// Path to a fixture under the Q reference fixture root (`RUSTFEP_REFERENCE`,
/// `Q_FIXTURES_DIR`, or `reference/system/`).
///
/// # Panics
///
/// If the file does not exist, with instructions to regenerate fixtures.
pub fn fixture(relative: &str) -> PathBuf {
    let path = fixtures_root().join(relative);
    assert!(
        path.is_file(),
        "missing Q reference fixture {}; set RUSTFEP_REFERENCE / Q_FIXTURES_DIR or regenerate with \
         `python3 scripts/reference/qdyn_reference.py <Q checkout> [thrombin|relaxed]` \
         and check with `python3 scripts/reference/verify_fixtures.py` (see README)",
        path.display()
    );
    path
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_names_the_pinned_q_revision() {
        let text = std::fs::read_to_string(fixture("manifest.json")).unwrap();
        assert!(text.contains(crate::Q_REVISION));
    }
}
