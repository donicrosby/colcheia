//! The shared model home: where resolved checkpoints live and how the home's
//! location and the hub cache layout inside it are derived.
//!
//! The home's location is decided once, as a pure function over an injected
//! variable map, so the precedence is tested without mutating the process
//! environment. The layout knowledge — the repository folder's name, the
//! `refs` file a branch or tag records, the `snapshots` directory a full
//! commit sha keys — mirrors the hub client cache the dependency lays at its
//! tag; the loader settles into that same layout, so a home the hub's own
//! tooling laid is served without a request.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::error::CheckpointResolveError;

/// Resolve the model home — the hub cache directory — from an injected
/// variable map and the user's home directory.
///
/// The precedence, read from the hub client at its tag: `HF_HUB_CACHE`, then
/// `HUGGINGFACE_HUB_CACHE`, then the `hub` directory of the hub home, where
/// the hub home is `HF_HOME`, then `$XDG_CACHE_HOME/huggingface`, then
/// `~/.cache/huggingface`. An empty or unset map falls to the platform
/// default under `user_home`.
pub fn model_home(vars: &HashMap<String, String>, user_home: &Path) -> PathBuf {
    if let Some(cache) = vars.get("HF_HUB_CACHE") {
        return PathBuf::from(cache);
    }
    if let Some(cache) = vars.get("HUGGINGFACE_HUB_CACHE") {
        return PathBuf::from(cache);
    }
    let hub_home = vars
        .get("HF_HOME")
        .map(PathBuf::from)
        .or_else(|| {
            vars.get("XDG_CACHE_HOME")
                .map(|xdg| PathBuf::from(xdg).join("huggingface"))
        })
        .unwrap_or_else(|| user_home.join(".cache").join("huggingface"));
    hub_home.join("hub")
}

/// Split a remote reference into its owner and name, refusing — typed and
/// naming the reference — anything that is not a plain `owner/name` pair or
/// that carries path characters. The reference is the user's input; a
/// refusal is the answer, never a sanitized guess.
pub(crate) fn parse_reference(reference: &str) -> Result<(&str, &str), CheckpointResolveError> {
    let mut segments = reference.split('/');
    let (Some(owner), Some(name), None) = (segments.next(), segments.next(), segments.next())
    else {
        return Err(CheckpointResolveError::InvalidReference {
            reference: reference.to_string(),
        });
    };
    for component in [owner, name] {
        if !is_plain_component(component) {
            return Err(CheckpointResolveError::UnsafeReference {
                reference: reference.to_string(),
            });
        }
    }
    Ok((owner, name))
}

/// Validate a pinned revision — a tag or branch name, or a full commit sha,
/// taken exactly as given. Branches may carry `/`; anything that could
/// escape the home or read as a flag is refused.
pub(crate) fn validate_revision_pin(pin: &str) -> Result<(), CheckpointResolveError> {
    if pin.is_empty()
        || pin.contains("..")
        || pin.starts_with('-')
        || pin.starts_with('/')
        || pin.contains('\\')
        || pin.chars().any(char::is_control)
    {
        return Err(CheckpointResolveError::UnsafeRevision {
            revision: pin.to_string(),
        });
    }
    Ok(())
}

/// Validate one declared checkpoint file name. The names are published by
/// the architecture, not read from a request, and are refused anyway before
/// they reach a path join.
pub(crate) fn validate_file_name(file: &str) -> Result<(), CheckpointResolveError> {
    if file.is_empty()
        || file.contains("..")
        || file.starts_with('-')
        || file.starts_with('/')
        || file.contains('\\')
        || file.chars().any(char::is_control)
    {
        return Err(CheckpointResolveError::UnsafeFileName {
            file: file.to_string(),
        });
    }
    Ok(())
}

/// Whether `revision` is a full 40-hex commit sha, the only pin that settles
/// without consulting the home's `refs` or the hub.
pub(crate) fn is_full_sha(revision: &str) -> bool {
    revision.len() == 40 && revision.chars().all(|c| c.is_ascii_hexdigit())
}

/// The hub cache layout's repository folder for a validated reference:
/// `models--<owner>--<name>`.
pub(crate) fn repository_folder(reference: &str) -> Result<String, CheckpointResolveError> {
    let (owner, name) = parse_reference(reference)?;
    Ok(format!("models--{owner}--{name}"))
}

/// The `refs/<name>` file recording the commit sha a branch or tag resolved
/// to — the record the hub's tooling lays beside the snapshots.
pub(crate) fn ref_path(home: &Path, folder: &str, name: &str) -> PathBuf {
    home.join(folder).join("refs").join(name)
}

/// The `snapshots/<commit>` directory a full commit sha keys.
pub(crate) fn snapshot_dir(home: &Path, folder: &str, commit: &str) -> PathBuf {
    home.join(folder).join("snapshots").join(commit)
}

/// Read the commit sha the `refs/<name>` file records; `None` when the home
/// holds no record. An unreadable record is a typed refusal, not a miss.
pub(crate) fn read_ref(
    home: &Path,
    folder: &str,
    name: &str,
) -> Result<Option<String>, CheckpointResolveError> {
    match std::fs::read_to_string(ref_path(home, folder, name)) {
        Ok(record) => Ok(Some(record.trim().to_string())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(source) => Err(CheckpointResolveError::HomeIo {
            path: ref_path(home, folder, name),
            source,
        }),
    }
}

/// Record the commit sha a tag or branch resolved to in the home's
/// `refs/<name>` file, the layout the hub's tooling lays.
pub(crate) fn write_ref(
    home: &Path,
    folder: &str,
    name: &str,
    commit: &str,
) -> Result<(), CheckpointResolveError> {
    let path = ref_path(home, folder, name);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|source| CheckpointResolveError::HomeIo {
            path: path.clone(),
            source,
        })?;
    }
    std::fs::write(&path, commit).map_err(|source| CheckpointResolveError::HomeIo { path, source })
}

fn is_plain_component(component: &str) -> bool {
    !component.is_empty()
        && component != "."
        && component != ".."
        && !component.starts_with('-')
        && !component.contains('\\')
        && !component.chars().any(char::is_control)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};

    use super::{
        is_full_sha, model_home, parse_reference, repository_folder, validate_file_name,
        validate_revision_pin,
    };
    use crate::error::CheckpointResolveError;

    fn vars(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect()
    }

    #[test]
    fn model_home_precedence_follows_the_hub_client_at_its_tag() {
        let home = Path::new("/home/user");
        let all = vars(&[
            ("HF_HUB_CACHE", "/first"),
            ("HUGGINGFACE_HUB_CACHE", "/second"),
            ("HF_HOME", "/hf-home"),
            ("XDG_CACHE_HOME", "/xdg"),
        ]);
        assert_eq!(model_home(&all, home), PathBuf::from("/first"));

        let second = vars(&[
            ("HUGGINGFACE_HUB_CACHE", "/second"),
            ("HF_HOME", "/hf-home"),
            ("XDG_CACHE_HOME", "/xdg"),
        ]);
        assert_eq!(model_home(&second, home), PathBuf::from("/second"));

        let hf_home = vars(&[("HF_HOME", "/hf-home"), ("XDG_CACHE_HOME", "/xdg")]);
        assert_eq!(model_home(&hf_home, home), PathBuf::from("/hf-home/hub"));

        let xdg = vars(&[("XDG_CACHE_HOME", "/xdg")]);
        assert_eq!(
            model_home(&xdg, home),
            PathBuf::from("/xdg/huggingface/hub")
        );

        // An empty map falls to the platform default under the user home.
        let empty = vars(&[]);
        assert_eq!(
            model_home(&empty, home),
            PathBuf::from("/home/user/.cache/huggingface/hub")
        );
    }

    #[test]
    fn repository_folder_names_the_hub_cache_layout_entry() {
        assert_eq!(
            repository_folder("openai/whisper-large-v3-turbo").expect("a valid reference"),
            "models--openai--whisper-large-v3-turbo"
        );
    }

    #[test]
    fn a_reference_is_refused_not_sanitized() {
        for reference in [
            "no-owner-segment",
            "org/name/extra",
            "org//name",
            "org/../name",
            "-org/name",
            "org\\name/extra",
        ] {
            let parsed = parse_reference(reference);
            assert!(
                matches!(
                    parsed,
                    Err(CheckpointResolveError::InvalidReference { .. })
                        | Err(CheckpointResolveError::UnsafeReference { .. })
                ),
                "reference {reference:?} is refused"
            );
            assert!(repository_folder(reference).is_err());
        }
    }

    #[test]
    fn a_full_sha_settles_without_a_hub_and_a_pin_is_taken_as_given() {
        let sha = "a94a8fe5ccb19ba61c4c0873d391e987982fbbd3";
        assert!(is_full_sha(sha));
        assert!(is_full_sha(&sha.to_uppercase()));
        assert!(!is_full_sha("v1.0.0"));
        assert!(!is_full_sha(&sha[..39]));

        // A tag that looks like a short sha and a branch with a slash are
        // both taken exactly as given.
        validate_revision_pin("v1.0.0").expect("a tag is a valid pin");
        validate_revision_pin("feature/decode-loop").expect("a branch is a valid pin");
    }

    #[test]
    fn a_revision_or_file_that_could_escape_is_refused() {
        for pin in ["../escape", "/absolute", "-flag", "bad\\name", ".."] {
            assert!(
                matches!(
                    validate_revision_pin(pin),
                    Err(CheckpointResolveError::UnsafeRevision { .. })
                ),
                "revision {pin:?} is refused"
            );
        }
        for file in ["../escape", "/absolute", "-flag", "bad\\name", ".."] {
            assert!(
                matches!(
                    validate_file_name(file),
                    Err(CheckpointResolveError::UnsafeFileName { .. })
                ),
                "file {file:?} is refused"
            );
        }
    }
}
