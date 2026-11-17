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

/// Path to a fixture under `reference/system/`.
///
/// # Panics
///
/// If the file does not exist, with instructions to regenerate fixtures.
pub fn fixture(relative: &str) -> PathBuf {
    let path = repository_root().join("reference/system").join(relative);
    assert!(
        path.is_file(),
        "missing Q reference fixture {}; regenerate with \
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
