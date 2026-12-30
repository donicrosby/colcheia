//! The generic git file fetch: a shallow fetch of one revision into a
//! scratch repository, and the file's blob read from the fetched commit's
//! tree.
//!
//! Every function takes plain strings and knows no checkpoint model: a
//! checkpoint with a git component composes this module the way the
//! detector-weights resolution does.

use url::Url;

use crate::error::{format_git_host, RedactedSummary};

/// The single-file git fetch the checkpoint resolution delegates to: gix, or
/// a fake in tests.
pub trait GitFileFetch {
    /// Fetch the file at `path` from the git repository at `url` at
    /// `revision`, returning its bytes.
    fn fetch_file(&self, url: &str, revision: &str, path: &str)
        -> Result<Vec<u8>, GitFetchFailure>;
}

/// What failed a git file fetch, typed by how the resolution recovers.
#[derive(Debug)]
pub enum GitFetchFailure {
    /// The fetch failed transiently: a request that failed by timeout or
    /// connect error (DNS, connect, TLS, timeout), or a server that
    /// answered 500, 502, 503 or 504.
    Transient {
        /// The failure that broke the fetch.
        cause: TransientCause,
    },
    /// The remote refused the request: not found, unauthorized or
    /// forbidden.
    Refused {
        /// The HTTP status the remote answered with.
        status: u16,
    },
    /// The fetch failed for another reason, named by the typed git file
    /// error.
    Failed {
        /// The typed error naming the failure.
        source: GitFileError,
    },
}

/// The kind of a transient git fetch failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransientCause {
    /// The connection could not be opened: DNS or connect.
    Connect,
    /// The TLS handshake failed.
    Tls,
    /// The request timed out.
    Timeout,
    /// The server answered a retryable HTTP status: 500, 502, 503 or 504.
    ServerStatus(u16),
}

impl std::fmt::Display for TransientCause {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Connect => f.write_str("the git remote could not be reached"),
            Self::Tls => f.write_str("the TLS handshake with the git remote failed"),
            Self::Timeout => f.write_str("the git remote request timed out"),
            Self::ServerStatus(status) => {
                write!(f, "the git remote answered HTTP status {status}")
            }
        }
    }
}

impl std::error::Error for TransientCause {}

/// What failed a git file fetch at the generic level: the repository has no
/// such revision, the fetched tree has no file at the path, the transport
/// could not reach the repository, or the transport failed otherwise.
#[derive(Debug, thiserror::Error)]
pub enum GitFileError {
    /// The git repository has no such revision.
    #[error(
        "the git repository{} has no revision `{revision}`",
        format_git_host(.host.as_deref())
    )]
    RevisionUnknown {
        /// The host the URL names, when it parses and carries one.
        host: Option<String>,
        /// The revision the source names.
        revision: String,
    },
    /// The fetched commit's tree has no file blob at the path a git
    /// reference names.
    #[error(
        "the git repository{} has no file `{path}` at revision `{revision}`",
        format_git_host(.host.as_deref())
    )]
    PathAbsent {
        /// The host the URL names, when it parses and carries one.
        host: Option<String>,
        /// The revision the source names.
        revision: String,
        /// The path within the repository that names no file.
        path: String,
    },
    /// A git transport failure other than an unreachable repository or an
    /// unknown revision.
    #[error(
        "fetching from the git repository{} at revision `{revision}` failed: {source}",
        format_git_host(.host.as_deref())
    )]
    Transport {
        /// The host the URL names, when it parses and carries one.
        host: Option<String>,
        /// The revision the source names.
        revision: String,
        /// The failure summary that failed the fetch, with any URL userinfo
        /// removed.
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// The git repository could not be reached: the transport did not
    /// connect, or the URL names no repository.
    #[error(
        "the git repository{} could not be reached at revision `{revision}`: {source}",
        format_git_host(.host.as_deref())
    )]
    Unreachable {
        /// The host the URL names, when it parses and carries one.
        host: Option<String>,
        /// The revision the source names.
        revision: String,
        /// The failure summary that kept the repository from being reached,
        /// with any URL userinfo removed.
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
}

/// The git fetch over gix: a shallow fetch of one revision into a scratch
/// repository, and the file's blob read from the fetched commit's tree.
pub(crate) struct GixGitFileFetch;

impl GitFileFetch for GixGitFileFetch {
    fn fetch_file(
        &self,
        url: &str,
        revision: &str,
        path: &str,
    ) -> Result<Vec<u8>, GitFetchFailure> {
        let host = git_host(url);
        let candidates = git_revision_candidates(revision);
        for (index, candidate) in candidates.iter().enumerate() {
            match fetch_git_file_at(url, candidate, revision, path, host.as_deref()) {
                Ok(fetched) => return Ok(fetched.bytes),
                Err(GitFetchFailure::Failed {
                    source: GitFileError::RevisionUnknown { .. },
                }) if index + 1 < candidates.len() => {}
                Err(failure) => return Err(failure),
            }
        }
        Err(GitFetchFailure::Failed {
            source: GitFileError::RevisionUnknown {
                host,
                revision: revision.to_string(),
            },
        })
    }
}

/// A file fetched from a git repository, and the commit it was read at.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the resolved commit is read by the network fetch test"
    )
)]
pub(crate) struct GitFileRequest {
    /// The commit whose tree carries the file.
    pub(crate) commit: gix::ObjectId,
    /// The bytes of the file at its path in that tree.
    pub(crate) bytes: Vec<u8>,
}

/// Whether a git revision pins the file: a full 40-hex commit sha or a full
/// tag ref (`refs/tags/...`). A branch ref (`refs/heads/...`), `HEAD` and a
/// short name — which may name a branch — are moving, so they are fetched
/// before the cache is consulted.
pub(crate) fn git_revision_is_pinned(revision: &str) -> bool {
    gix::ObjectId::from_hex(revision.as_bytes()).is_ok() || revision.starts_with("refs/tags/")
}

/// The host a git source's URL names, when it parses and carries one; the
/// URL's userinfo part is never returned.
pub(crate) fn git_host(url: &str) -> Option<String> {
    Url::parse(url)
        .ok()
        .and_then(|url| url.host_str().map(str::to_string))
        .filter(|host| !host.is_empty())
}

/// The full revision specifiers a source's revision is fetched as: a full
/// object id, `HEAD` and a full ref name as written; any other name is tried
/// as a tag first and as a branch second, the order git resolves a short
/// name in.
pub(crate) fn git_revision_candidates(revision: &str) -> Vec<String> {
    if revision == "HEAD"
        || revision.starts_with("refs/")
        || gix::ObjectId::from_hex(revision.as_bytes()).is_ok()
    {
        vec![revision.to_string()]
    } else {
        vec![
            format!("refs/tags/{revision}"),
            format!("refs/heads/{revision}"),
        ]
    }
}

/// Fetch the repository at `url` for one full revision specifier and read
/// the blob at `path` from the fetched commit's tree.
///
/// The handshake (the ref map) and the pack receive are separate calls, so
/// a failure is classified by the phase that failed: an error before the
/// handshake completed leaves the repository unreachable or failed, and a
/// non-transient error after it, for a full object-id specifier, is the
/// server refusing an object it does not have.
pub(crate) fn fetch_git_file_at(
    url: &str,
    spec: &str,
    revision: &str,
    path: &str,
    host: Option<&str>,
) -> Result<GitFileRequest, GitFetchFailure> {
    let failed = |source: GitFileError| GitFetchFailure::Failed { source };
    let handshake_failure = |error: &gix::Error| match transport_failure(error) {
        Some(failure) => failure,
        None => failed(GitFileError::Unreachable {
            host: host.map(str::to_string),
            revision: revision.to_string(),
            source: Box::new(RedactedSummary::new(error)),
        }),
    };
    let scratch = tempfile::tempdir()
        .map_err(|source| failed(git_transport_error(source, host, revision)))?;
    let prepare = gix::prepare_clone_bare(url, scratch.path().join("weights"))
        .map_err(|error| handshake_failure(&error))?;
    let prepare = prepare.with_revision(Some(spec.to_owned())).map_err(|_| {
        failed(GitFileError::RevisionUnknown {
            host: host.map(str::to_string),
            revision: revision.to_string(),
        })
    })?;
    let prepare = prepare.with_shallow(gix::remote::fetch::Shallow::DepthAtRemote(
        std::num::NonZeroU32::MIN,
    ));
    let repository = prepare.persist();
    let revision_spec = gix::refspec::parse(
        gix::bstr::BStr::new(spec),
        gix::refspec::parse::Operation::Fetch,
    )
    .map_err(|error| failed(git_transport_error(error, host, revision)))?
    .to_owned();
    let spec_is_object_id = gix::ObjectId::from_hex(spec.as_bytes()).is_ok();

    let remote = repository
        .remote_at(url)
        .map_err(|error| failed(git_transport_error(error, host, revision)))?
        .with_fetch_tags(gix::remote::fetch::Tags::None);
    let connection = remote
        .connect(gix::remote::Direction::Fetch)
        .map_err(|error| match transport_failure(&error) {
            Some(failure) => failure,
            None => failed(unreachable_or_transport(&error, host, revision)),
        })?;
    let pending_pack = connection
        .prepare_fetch(
            gix::progress::Discard,
            gix::remote::ref_map::Options {
                extra_refspecs: vec![revision_spec.clone()],
                ..Default::default()
            },
        )
        .map_err(|error| match transport_failure(&error) {
            Some(failure) => failure,
            None => failed(unreachable_or_transport(&error, host, revision)),
        })?;
    if revision_mapping(pending_pack.ref_map(), &revision_spec).is_none() {
        return Err(failed(GitFileError::RevisionUnknown {
            host: host.map(str::to_string),
            revision: revision.to_string(),
        }));
    }
    let interrupt = std::sync::atomic::AtomicBool::new(false);
    let outcome = pending_pack
        .with_write_packed_refs_only(true)
        .with_shallow(gix::remote::fetch::Shallow::DepthAtRemote(
            std::num::NonZeroU32::MIN,
        ))
        .receive(gix::progress::Discard, &interrupt)
        .map_err(|error| fetch_phase_failure(error, host, revision, spec_is_object_id))?;
    let revision_id = revision_mapping(&outcome.ref_map, &revision_spec)
        .and_then(|mapping| mapping.remote.peeled_id().map(|id| id.to_owned()))
        .ok_or_else(|| {
            failed(GitFileError::RevisionUnknown {
                host: host.map(str::to_string),
                revision: revision.to_string(),
            })
        })?;
    let commit = repository
        .find_object(revision_id)
        .map_err(|error| failed(git_transport_error(error, host, revision)))?
        .peel_to_commit()
        .map_err(|error| failed(git_transport_error(error, host, revision)))?;
    let commit_id = commit.id().detach();
    let tree = commit
        .tree()
        .map_err(|error| failed(git_transport_error(error, host, revision)))?;
    let entry = tree
        .lookup_entry_by_path(path)
        .map_err(|error| failed(git_transport_error(error, host, revision)))?
        .ok_or_else(|| {
            failed(GitFileError::PathAbsent {
                host: host.map(str::to_string),
                revision: revision.to_string(),
                path: path.to_string(),
            })
        })?;
    let blob = entry
        .object()
        .map_err(|error| failed(git_transport_error(error, host, revision)))?
        .try_into_blob()
        .map_err(|_| {
            failed(GitFileError::PathAbsent {
                host: host.map(str::to_string),
                revision: revision.to_string(),
                path: path.to_string(),
            })
        })?;
    Ok(GitFileRequest {
        commit: commit_id,
        bytes: blob.detach().data,
    })
}

/// The typed failure a failed fetch phase reports: an unknown revision
/// when the remote has no such revision, an unreachable repository when
/// the transport could not connect or the URL names no repository, and a
/// transport failure otherwise.
///
/// A full object-id specifier's refusal after a successful handshake is an
/// unknown revision without reading the error text; a ref-name candidate's
/// is read from the failure text [`revision_unknown`] matches.
fn git_fetch_error(
    error: gix::Error,
    host: Option<&str>,
    revision: &str,
    spec_is_object_id: bool,
) -> GitFileError {
    if spec_is_object_id || revision_unknown(&error) {
        GitFileError::RevisionUnknown {
            host: host.map(str::to_string),
            revision: revision.to_string(),
        }
    } else {
        unreachable_or_transport(&error, host, revision)
    }
}

/// The typed failure a failed fetch reports when the error is neither a
/// transport failure nor an unknown revision: an unreachable repository
/// when the error is retryable or not found, and a transport failure
/// otherwise. No error text is read.
pub(crate) fn unreachable_or_transport(
    error: &gix::Error,
    host: Option<&str>,
    revision: &str,
) -> GitFileError {
    if error.is_retryable() || error.is_not_found() {
        GitFileError::Unreachable {
            host: host.map(str::to_string),
            revision: revision.to_string(),
            source: Box::new(RedactedSummary::new(error)),
        }
    } else {
        git_transport_error(error, host, revision)
    }
}

/// The failure the fetch phase reports: a transient or refused transport
/// failure when the error is one of those, otherwise the typed error
/// [`git_fetch_error`] builds from it.
pub(crate) fn fetch_phase_failure(
    error: gix::Error,
    host: Option<&str>,
    revision: &str,
    spec_is_object_id: bool,
) -> GitFetchFailure {
    match transport_failure(&error) {
        Some(failure) => failure,
        None => GitFetchFailure::Failed {
            source: git_fetch_error(error, host, revision, spec_is_object_id),
        },
    }
}

/// The ref-map entry answering a revision's one-sided refspec: the same
/// lookup gix's own fetch performs after the handshake, before a pack is
/// negotiated, to decide whether the remote has the revision.
fn revision_mapping<'a>(
    ref_map: &'a gix::remote::fetch::RefMap,
    revision_spec: &gix::refspec::RefSpec,
) -> Option<&'a gix::remote::fetch::refmap::Mapping> {
    ref_map.mappings.iter().find(|mapping| {
        mapping
            .spec_index
            .get(&ref_map.refspecs, &ref_map.extra_refspecs)
            == Some(revision_spec)
    })
}

/// The transient or refused failure a gix error carries, when it is one of
/// the transport failures the resolution recovers from.
///
/// Read at the pin — gix 0.91.0, gix-transport 0.63.0, gix-error 0.5.3 — the
/// blocking HTTP transport is the reqwest one,
/// `gix-transport-0.63.0/src/client/blocking_io/http/reqwest/remote.rs`.
/// `gix_transport::client::Error`
/// (`gix-transport-0.63.0/src/client/non_io_types.rs:96-122`) carries it as
/// its `Http(gix_error::Error)` or `Io(std::io::Error)` variant, and the
/// walk reads both:
///
/// - a request failure keeps the `reqwest::Error` as its source (lines
///   230-233, `Error::other`), and `is_timeout()` and `is_connect()` — a
///   TLS handshake failure lands in `is_connect()`, the transport carrying
///   no TLS-specific error kind at this pin — are the retryable classes
///   `classify_reqwest` marks at lines 25-26;
/// - a non-success response keeps `reqwest::Error::status()` (lines
///   212-229): 500, 502, 503 and 504 are retryable by `is_server_error()`
///   at line 25, and 403 is `Class::PermissionDenied` at line 22;
/// - a 401 response is an `io::Error` of kind `PermissionDenied` carrying
///   `AuthenticationRequired` (lines 213-216) — the only site in the
///   transport that builds that kind, and it keeps no status number, so 401
///   is the status read there;
/// - a connect error also surfaces as an `io::Error` (`Error::other`, line
///   233) whose kind is `TimedOut` or a connection kind.
///
/// Anything else stays with the typed error [`git_fetch_error`] builds.
fn transport_failure(error: &gix::Error) -> Option<GitFetchFailure> {
    for source in error.iter_errors() {
        if let Some(request) = source.downcast_ref::<reqwest::Error>() {
            if let Some(status) = request.status() {
                if let Some(failure) = status_failure(status.as_u16()) {
                    return Some(failure);
                }
            }
            if request.is_timeout() {
                return Some(GitFetchFailure::Transient {
                    cause: TransientCause::Timeout,
                });
            }
            if request.is_connect() {
                return Some(GitFetchFailure::Transient {
                    cause: TransientCause::Connect,
                });
            }
        }
        if let Some(io) = source.downcast_ref::<std::io::Error>() {
            match io.kind() {
                std::io::ErrorKind::TimedOut => {
                    return Some(GitFetchFailure::Transient {
                        cause: TransientCause::Timeout,
                    });
                }
                std::io::ErrorKind::ConnectionRefused
                | std::io::ErrorKind::ConnectionReset
                | std::io::ErrorKind::ConnectionAborted
                | std::io::ErrorKind::NotConnected => {
                    return Some(GitFetchFailure::Transient {
                        cause: TransientCause::Connect,
                    });
                }
                std::io::ErrorKind::PermissionDenied => {
                    return Some(GitFetchFailure::Refused { status: 401 });
                }
                _ => {}
            }
        }
    }
    None
}

/// The failure an HTTP status from a git transport is: 500, 502, 503 and
/// 504 are transient, and 401, 403 and 404 are refusals. Any other status
/// stays with the typed fetch error.
pub(crate) fn status_failure(status: u16) -> Option<GitFetchFailure> {
    match status {
        500 | 502 | 503 | 504 => Some(GitFetchFailure::Transient {
            cause: TransientCause::ServerStatus(status),
        }),
        401 | 403 | 404 => Some(GitFetchFailure::Refused { status }),
        _ => None,
    }
}

/// Whether the failure text says a ref-name candidate is unknown (never
/// a full object id, whose refusal is classified by the phase that
/// failed): gix's client-side message for a ref absent from the remote's
/// ref map, or an upload-pack server answering a want for a ref it does
/// not provide with a `not our ref` error line.
fn revision_unknown(error: &gix::Error) -> bool {
    error.iter_errors().any(|error| {
        let text = error.to_string();
        text.contains("didn't have the requested revision") || text.contains("not our ref")
    })
}

/// A git transport failure that is neither an unknown revision nor an
/// unreachable repository.
pub(crate) fn git_transport_error(
    source: impl std::error::Error,
    host: Option<&str>,
    revision: &str,
) -> GitFileError {
    GitFileError::Transport {
        host: host.map(str::to_string),
        revision: revision.to_string(),
        source: Box::new(RedactedSummary::new(&source)),
    }
}
