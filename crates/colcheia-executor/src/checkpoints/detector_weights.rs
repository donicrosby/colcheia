//! The voice-activity detector's weights source: the source type and the
//! grammar a reference is written in.
//!
//! The weights variable accepts a local file path or a remote reference in one
//! of three forms — a hub reference (`org/name:file`), a git reference
//! (`git+<url>#<revision>:<path>`), or a release reference
//! (`release:<owner>/<repo>#<tag>:<asset>`). Parsing a reference yields a
//! [`DetectorWeightsSource`]; fetching its bytes is the fetch step's concern.

use std::path::{Path, PathBuf};

use url::{Host, Url};

use crate::checkpoint::Revision;
use crate::checkpoints::home::{parse_reference, validate_file_name};
use crate::error::DetectorWeightsError;

/// Where the voice-activity detector's weights come from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DetectorWeightsSource {
    /// Weights read from a local file.
    Local(PathBuf),
    /// One file from a hub repository.
    Hub {
        /// The hub repository, written `org/name`.
        reference: String,
        /// The file's name within the repository.
        file: String,
        /// The revision the file is read at.
        revision: Revision,
    },
    /// One file from a git repository at a revision.
    Git {
        /// The repository URL as the reference wrote it, a userinfo part
        /// included: the credentials are the operator's.
        url: String,
        /// The revision the file is read at.
        revision: String,
        /// The file's path within the repository.
        path: String,
    },
    /// One asset of a repository release.
    Release {
        /// The repository's owner.
        owner: String,
        /// The repository's name.
        repo: String,
        /// The release's tag.
        tag: String,
        /// The asset's file name.
        asset: String,
    },
}

/// Parse a detector-weights reference into its source.
///
/// `revision` is the value of the revision variable: it pins a hub reference
/// and supplies a git reference's revision when the fragment leaves it empty
/// (`git+<url>#:<path>`). A release reference carries its own tag and a local
/// path carries no revision, so neither reads this value.
///
/// A URL is taken as written, a userinfo part included; a git reference's
/// refusal names its host only, never the URL.
///
/// # Errors
///
/// Returns [`DetectorWeightsError::UnrecognizedReference`] when the value
/// matches no form above and names no existing file, and the matching form's
/// refusal when the value's parts do not parse.
pub fn parse_detector_weights_source(
    reference: &str,
    revision: Option<&str>,
) -> Result<DetectorWeightsSource, DetectorWeightsError> {
    let revision = revision.filter(|value| !value.is_empty());
    if let Some(rest) = reference.strip_prefix("release:") {
        return parse_release(rest, reference);
    }
    if let Some(rest) = reference.strip_prefix("git+") {
        return parse_git(rest, revision);
    }
    if let Some(result) = parse_hub(reference, revision) {
        return result;
    }
    if Path::new(reference).is_file() {
        return Ok(DetectorWeightsSource::Local(PathBuf::from(reference)));
    }
    Err(unrecognized(reference))
}

/// Parse `org/name:file`; `None` when the repository part is not an `org/name`
/// pair, leaving the value to the local-file and unrecognized branches.
fn parse_hub(
    reference: &str,
    revision: Option<&str>,
) -> Option<Result<DetectorWeightsSource, DetectorWeightsError>> {
    let (repository, file) = reference.split_once(':')?;
    parse_reference(repository).ok()?;
    if validate_file_name(file).is_err() {
        return Some(Err(DetectorWeightsError::InvalidHubReference {
            reference: reference.to_string(),
        }));
    }
    let revision = match revision {
        Some(revision) => Revision::Pinned(revision.to_string()),
        None => Revision::Latest,
    };
    Some(Ok(DetectorWeightsSource::Hub {
        reference: repository.to_string(),
        file: file.to_string(),
        revision,
    }))
}

/// Parse `<owner>/<repo>#<tag>:<asset>` after the `release:` prefix.
fn parse_release(
    rest: &str,
    reference: &str,
) -> Result<DetectorWeightsSource, DetectorWeightsError> {
    let invalid = || DetectorWeightsError::InvalidReleaseReference {
        reference: reference.to_string(),
    };
    let Some((repository, tag_and_asset)) = rest.split_once('#') else {
        return Err(invalid());
    };
    let Ok((owner, repo)) = parse_reference(repository) else {
        return Err(invalid());
    };
    let Some((tag, asset)) = tag_and_asset.split_once(':') else {
        return Err(invalid());
    };
    if tag.is_empty() || validate_file_name(asset).is_err() {
        return Err(invalid());
    }
    Ok(DetectorWeightsSource::Release {
        owner: owner.to_string(),
        repo: repo.to_string(),
        tag: tag.to_string(),
        asset: asset.to_string(),
    })
}

/// Parse `<url>#<revision>:<path>` after the `git+` prefix.
fn parse_git(
    rest: &str,
    revision: Option<&str>,
) -> Result<DetectorWeightsSource, DetectorWeightsError> {
    let Some((url_text, fragment)) = rest.split_once('#') else {
        return Err(git_reference_error(rest));
    };
    let url = Url::parse(url_text).map_err(|_| DetectorWeightsError::InvalidGitUrl {
        host: unparseable_git_host(url_text),
    })?;
    let host = url.host_str().map(str::to_string);
    let Some((fragment_revision, path)) = fragment.split_once(':') else {
        return Err(DetectorWeightsError::InvalidGitReference { host });
    };
    if validate_file_name(path).is_err() {
        return Err(DetectorWeightsError::InvalidGitReference { host });
    }
    let revision = match (fragment_revision.is_empty(), revision) {
        (false, _) => fragment_revision.to_string(),
        (true, Some(revision)) => revision.to_string(),
        (true, None) => return Err(DetectorWeightsError::MissingGitRevision { host }),
    };
    Ok(DetectorWeightsSource::Git {
        url: url_text.to_string(),
        revision,
        path: path.to_string(),
    })
}

/// Build the refusal for a git reference whose `#` fragment is missing. The
/// URL is never named: the host is named when the URL text names one.
fn git_reference_error(url_text: &str) -> DetectorWeightsError {
    match Url::parse(url_text) {
        Ok(url) => DetectorWeightsError::InvalidGitReference {
            host: url.host_str().map(str::to_string),
        },
        Err(_) => DetectorWeightsError::InvalidGitUrl {
            host: unparseable_git_host(url_text),
        },
    }
}

/// The host an unparseable git URL text names, when its authority carries a
/// well-formed host. Userinfo and port are never returned; a text with no
/// scheme or no host yields `None`.
fn unparseable_git_host(url_text: &str) -> Option<String> {
    let (_, after_scheme) = url_text.split_once("://")?;
    let authority_end = after_scheme
        .find(['/', '?', '#', '\\'])
        .unwrap_or(after_scheme.len());
    let authority = &after_scheme[..authority_end];
    let host_port = authority
        .rsplit_once('@')
        .map_or(authority, |(_, host_port)| host_port);
    let host = if host_port.starts_with('[') {
        let close = host_port.find(']')?;
        &host_port[..=close]
    } else {
        host_port
            .split_once(':')
            .map_or(host_port, |(host, _)| host)
    };
    Host::parse(host).ok().map(|host| host.to_string())
}

/// Build the refusal for a value that matched no grammar and names no existing
/// file. A value that is itself a URL with a userinfo part never reaches the
/// error: only its host is named.
fn unrecognized(reference: &str) -> DetectorWeightsError {
    match Url::parse(reference) {
        Ok(url) if !url.username().is_empty() || url.password().is_some() => {
            DetectorWeightsError::InvalidGitReference {
                host: url.host_str().map(str::to_string),
            }
        }
        _ => DetectorWeightsError::UnrecognizedReference {
            reference: reference.to_string(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_detector_weights_source, DetectorWeightsSource};
    use crate::checkpoint::Revision;
    use crate::error::DetectorWeightsError;

    const REVISION: &str = "65882eee9f5cdbeeb2d877f1131d48cf241b327d";

    #[test]
    fn a_release_reference_parses_owner_repo_tag_and_asset() {
        let source = parse_detector_weights_source(
            "release:SYSTRAN/faster-whisper#v1.2.1:silero_vad_v6.onnx",
            None,
        )
        .expect("a release reference parses");
        assert_eq!(
            source,
            DetectorWeightsSource::Release {
                owner: "SYSTRAN".to_string(),
                repo: "faster-whisper".to_string(),
                tag: "v1.2.1".to_string(),
                asset: "silero_vad_v6.onnx".to_string(),
            }
        );
    }

    #[test]
    fn malformed_release_references_are_refused_naming_the_value() {
        for reference in [
            "release:SYSTRAN/faster-whisper",
            "release:SYSTRAN/faster-whisper#v1.2.1",
            "release:SYSTRAN#v1.2.1:silero_vad_v6.onnx",
            "release:SYSTRAN/faster-whisper#:silero_vad_v6.onnx",
            "release:SYSTRAN/faster-whisper#v1.2.1:",
            "release:SYSTRAN/faster-whisper#v1.2.1:../silero_vad_v6.onnx",
        ] {
            let error = parse_detector_weights_source(reference, None)
                .expect_err("a malformed release reference is refused");
            assert!(
                matches!(
                    error,
                    DetectorWeightsError::InvalidReleaseReference { reference: ref reference_value }
                        if reference_value == reference
                ),
                "{reference}: {error:?}"
            );
            assert!(error.to_string().contains(reference), "{error}");
        }
    }

    #[test]
    fn a_git_reference_parses_url_revision_and_path() {
        let reference = format!(
            "git+https://github.com/SYSTRAN/faster-whisper#{REVISION}:faster_whisper/assets/silero_vad_v6.onnx"
        );
        let source =
            parse_detector_weights_source(&reference, None).expect("a git reference parses");
        assert_eq!(
            source,
            DetectorWeightsSource::Git {
                url: "https://github.com/SYSTRAN/faster-whisper".to_string(),
                revision: REVISION.to_string(),
                path: "faster_whisper/assets/silero_vad_v6.onnx".to_string(),
            }
        );
    }

    #[test]
    fn a_git_reference_takes_the_revision_variable_when_its_fragment_leaves_it_empty() {
        let source = parse_detector_weights_source(
            "git+https://github.com/SYSTRAN/faster-whisper#:faster_whisper/assets/silero_vad_v6.onnx",
            Some(REVISION),
        )
        .expect("the revision variable supplies the revision");
        assert_eq!(
            source,
            DetectorWeightsSource::Git {
                url: "https://github.com/SYSTRAN/faster-whisper".to_string(),
                revision: REVISION.to_string(),
                path: "faster_whisper/assets/silero_vad_v6.onnx".to_string(),
            }
        );
    }

    #[test]
    fn a_git_reference_without_a_revision_is_refused_naming_the_host() {
        let error = parse_detector_weights_source(
            "git+https://github.com/SYSTRAN/faster-whisper#:faster_whisper/assets/silero_vad_v6.onnx",
            None,
        )
        .expect_err("a git reference names no revision");
        assert!(
            matches!(
                error,
                DetectorWeightsError::MissingGitRevision { ref host }
                    if host.as_deref() == Some("github.com")
            ),
            "{error:?}"
        );
        assert!(error.to_string().contains("github.com"), "{error}");
    }

    #[test]
    fn a_git_reference_with_userinfo_parses_as_written_and_refusals_name_only_the_host() {
        let url = "https://operator:secret@git.example.com/org/repo";
        let source =
            parse_detector_weights_source(&format!("git+{url}#{REVISION}:models/vad.onnx"), None)
                .expect("a URL with a userinfo part is accepted as written");
        assert_eq!(
            source,
            DetectorWeightsSource::Git {
                url: url.to_string(),
                revision: REVISION.to_string(),
                path: "models/vad.onnx".to_string(),
            }
        );

        for malformed in [
            format!("git+{url}"),
            format!("git+{url}#{REVISION}"),
            format!("git+{url}#{REVISION}:"),
            format!("git+{url}#:models/vad.onnx"),
        ] {
            let error = parse_detector_weights_source(&malformed, None)
                .expect_err("a malformed git reference is refused");
            for text in [error.to_string(), format!("{error:?}")] {
                assert!(text.contains("git.example.com"), "{text}");
                assert!(!text.contains("operator"), "{text}");
                assert!(!text.contains("secret"), "{text}");
                assert!(!text.contains("https://"), "{text}");
                assert!(!text.contains(url), "{text}");
            }
        }
    }

    #[test]
    fn a_git_reference_with_an_unparseable_url_is_refused_without_echoing_it() {
        let error = parse_detector_weights_source(
            &format!("git+not a url#{REVISION}:models/vad.onnx"),
            None,
        )
        .expect_err("an unparseable URL is refused");
        assert!(
            matches!(error, DetectorWeightsError::InvalidGitUrl { ref host } if host.is_none()),
            "{error:?}"
        );
        let message = error.to_string();
        assert!(!message.contains("not a url"), "{message}");
        assert!(!message.contains("://"), "{message}");
        assert!(!message.contains('@'), "{message}");

        let url = "https://operator:secret@git.example.com:notaport/org/repo";
        for reference in [
            format!("git+{url}#{REVISION}:models/vad.onnx"),
            format!("git+{url}"),
        ] {
            let error = parse_detector_weights_source(&reference, None)
                .expect_err("an unparseable URL is refused");
            assert!(
                matches!(
                    error,
                    DetectorWeightsError::InvalidGitUrl { ref host }
                        if host.as_deref() == Some("git.example.com")
                ),
                "{error:?}"
            );
            for text in [error.to_string(), format!("{error:?}")] {
                assert!(text.contains("git.example.com"), "{text}");
                assert!(!text.contains("operator"), "{text}");
                assert!(!text.contains("secret"), "{text}");
                assert!(!text.contains('@'), "{text}");
                assert!(!text.contains("://"), "{text}");
                assert!(!text.contains(url), "{text}");
            }
        }
    }

    #[test]
    fn a_git_reference_with_an_unsafe_path_is_refused_naming_the_host() {
        let error = parse_detector_weights_source(
            &format!("git+https://github.com/SYSTRAN/faster-whisper#{REVISION}:../weights.onnx"),
            None,
        )
        .expect_err("an unsafe path is refused");
        assert!(
            matches!(
                error,
                DetectorWeightsError::InvalidGitReference { ref host }
                    if host.as_deref() == Some("github.com")
            ),
            "{error:?}"
        );
    }

    #[test]
    fn a_hub_reference_parses_repository_file_and_revision() {
        assert_eq!(
            parse_detector_weights_source("SYSTRAN/silero-vad:silero_vad_v6.onnx", None)
                .expect("a hub reference parses"),
            DetectorWeightsSource::Hub {
                reference: "SYSTRAN/silero-vad".to_string(),
                file: "silero_vad_v6.onnx".to_string(),
                revision: Revision::Latest,
            }
        );
        assert_eq!(
            parse_detector_weights_source("SYSTRAN/silero-vad:silero_vad_v6.onnx", Some(REVISION))
                .expect("a hub reference with a revision parses"),
            DetectorWeightsSource::Hub {
                reference: "SYSTRAN/silero-vad".to_string(),
                file: "silero_vad_v6.onnx".to_string(),
                revision: Revision::Pinned(REVISION.to_string()),
            }
        );
    }

    #[test]
    fn malformed_hub_references_are_refused_naming_the_value() {
        for reference in [
            "SYSTRAN/silero-vad:",
            "SYSTRAN/silero-vad:..",
            "SYSTRAN/silero-vad:../weights.onnx",
        ] {
            let error = parse_detector_weights_source(reference, None)
                .expect_err("a malformed hub reference is refused");
            assert!(
                matches!(
                    error,
                    DetectorWeightsError::InvalidHubReference { reference: ref reference_value }
                        if reference_value == reference
                ),
                "{reference}: {error:?}"
            );
            assert!(error.to_string().contains(reference), "{error}");
        }
    }

    #[test]
    fn an_existing_file_parses_as_local() {
        let path = std::env::temp_dir().join(format!(
            "colcheia-executor-detector-weights-{}.onnx",
            std::process::id()
        ));
        std::fs::write(&path, b"weights").expect("the temporary weights file is written");
        let reference = path.to_string_lossy().into_owned();
        let source = parse_detector_weights_source(&reference, None)
            .expect("an existing file parses as local");
        assert_eq!(source, DetectorWeightsSource::Local(path.clone()));
        std::fs::remove_file(&path).expect("the temporary weights file is removed");
    }

    #[test]
    fn a_path_that_names_no_existing_file_is_refused_naming_the_value() {
        let path = std::env::temp_dir().join(format!(
            "colcheia-executor-missing-weights-{}.onnx",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        let reference = path.to_string_lossy().into_owned();
        let error = parse_detector_weights_source(&reference, None)
            .expect_err("a missing path matches no source");
        assert!(
            matches!(
                error,
                DetectorWeightsError::UnrecognizedReference { reference: ref reference_value }
                    if reference_value.as_str() == reference
            ),
            "{error:?}"
        );
        assert!(error.to_string().contains(&reference), "{error}");
    }

    #[test]
    fn a_directory_names_no_local_file() {
        let directory = std::env::temp_dir();
        let reference = directory.to_string_lossy().into_owned();
        let error = parse_detector_weights_source(&reference, None)
            .expect_err("a directory is not a source");
        assert!(
            matches!(error, DetectorWeightsError::UnrecognizedReference { .. }),
            "{error:?}"
        );
    }

    #[test]
    fn a_value_matching_no_form_is_refused_naming_the_value() {
        for reference in ["", "weights.onnx", "org/name", "weightsonnx"] {
            let error = parse_detector_weights_source(reference, None)
                .expect_err("a value matching no form is refused");
            assert!(
                matches!(
                    error,
                    DetectorWeightsError::UnrecognizedReference { reference: ref reference_value }
                        if reference_value == reference
                ),
                "{reference}: {error:?}"
            );
            assert!(error.to_string().contains(reference), "{error}");
        }
    }

    #[test]
    fn a_bare_url_with_userinfo_is_refused_naming_only_the_host() {
        let reference = "https://operator:secret@git.example.com/org/repo#rev:path";
        let error = parse_detector_weights_source(reference, None)
            .expect_err("a URL without the git+ prefix is no source");
        let text = error.to_string();
        assert!(text.contains("git.example.com"), "{text}");
        assert!(!text.contains("operator"), "{text}");
        assert!(!text.contains("secret"), "{text}");
        assert!(!text.contains("https://"), "{text}");
    }
}
