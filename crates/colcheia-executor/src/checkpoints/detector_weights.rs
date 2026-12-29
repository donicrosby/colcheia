//! The voice-activity detector's weights source: the source type and the
//! grammar a reference is written in.
//!
//! The weights variable accepts a local file path or a remote reference in one
//! of three forms — a hub reference (`org/name:file`), a git reference
//! (`git+<url>#<revision>:<path>`), or a release reference
//! (`release:<owner>/<repo>#<tag>:<asset>`). Parsing a reference yields a
//! [`DetectorWeightsSource`]; [`fetch_detector_weights`] resolves a source to
//! its bytes and stores them in the weights cache.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use url::{Host, Url};

use crate::checkpoint::Revision;
use crate::checkpoints::home::{is_plain_component, parse_reference, validate_file_name};
use crate::checkpoints::hub::HubCheckpointLoader;
use crate::error::{CheckpointResolveError, DetectorWeightsError, RedactedSummary};

/// The host a release source reads from — the GitHub releases API — and the
/// host segment of a release source's cache file.
const RELEASE_HOST: &str = "github.com";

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

impl DetectorWeightsSource {
    /// The source kind: `local`, `hub`, `git` or `release`.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Local(_) => "local",
            Self::Hub { .. } => "hub",
            Self::Git { .. } => "git",
            Self::Release { .. } => "release",
        }
    }

    /// The host a remote source reads from: the git URL's host — never its
    /// userinfo part — for a git source, GitHub for a release source;
    /// `None` for a local path or a hub reference, which name no host.
    pub fn host(&self) -> Option<String> {
        match self {
            Self::Git { url, .. } => Url::parse(url)
                .ok()
                .and_then(|url| url.host_str().map(str::to_string)),
            Self::Release { .. } => Some(RELEASE_HOST.to_string()),
            Self::Local(_) | Self::Hub { .. } => None,
        }
    }

    /// The repository the source names: the hub reference, the git URL's
    /// path with its leading slash removed, `owner/repo` for a release
    /// source; `None` for a local path.
    pub fn repository(&self) -> Option<String> {
        match self {
            Self::Hub { reference, .. } => Some(reference.clone()),
            Self::Git { url, .. } => Url::parse(url)
                .ok()
                .map(|url| url.path().trim_start_matches('/').to_string()),
            Self::Release { owner, repo, .. } => Some(format!("{owner}/{repo}")),
            Self::Local(_) => None,
        }
    }

    /// The revision the source names: `latest` or the pinned revision for a
    /// hub reference, the revision for a git source, the tag for a release
    /// source; `None` for a local path.
    pub fn revision(&self) -> Option<String> {
        match self {
            Self::Hub { revision, .. } => Some(match revision {
                Revision::Latest => "latest".to_string(),
                Revision::Pinned(pin) => pin.clone(),
            }),
            Self::Git { revision, .. } => Some(revision.clone()),
            Self::Release { tag, .. } => Some(tag.clone()),
            Self::Local(_) => None,
        }
    }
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
    if !has_plain_components(tag) || validate_file_name(asset).is_err() {
        return Err(invalid());
    }
    Ok(DetectorWeightsSource::Release {
        owner: owner.to_string(),
        repo: repo.to_string(),
        tag: tag.to_string(),
        asset: asset.to_string(),
    })
}

/// Whether every `/`-separated component of `reference` is a plain path
/// component — non-empty, neither `.` nor `..`, and free of a leading
/// hyphen, a backslash or a control character. A reference keeps its own
/// nesting (`refs/tags/v1.2.1`), but no component of it can name a
/// directory above the cache file's parent.
fn has_plain_components(reference: &str) -> bool {
    reference.split('/').all(is_plain_component)
}

/// Parse `<url>#<revision>:<path>` after the `git+` prefix.
///
/// The host and every `/`-separated component of the revision must be plain
/// path components, so no part of the reference can step outside the cache
/// directory its cache file is joined under.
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
    if host
        .as_deref()
        .is_some_and(|host| !is_plain_component(host))
    {
        return Err(DetectorWeightsError::InvalidGitReference { host });
    }
    if url
        .path_segments()
        .into_iter()
        .flatten()
        .any(|segment| !segment.is_empty() && !is_plain_component(segment))
    {
        return Err(DetectorWeightsError::InvalidGitReference { host });
    }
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
    if !has_plain_components(&revision) {
        return Err(DetectorWeightsError::InvalidGitReference { host });
    }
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

/// The single-file hub fetch the detector-weights resolution delegates to:
/// the hub-backed loader, or a fake in tests.
pub trait HubFileFetch {
    /// Fetch `file` from `reference` at `revision`, returning its bytes.
    fn fetch_file(
        &self,
        reference: &str,
        file: &str,
        revision: &Revision,
    ) -> Result<Vec<u8>, CheckpointResolveError>;
}

impl HubFileFetch for HubCheckpointLoader {
    fn fetch_file(
        &self,
        reference: &str,
        file: &str,
        revision: &Revision,
    ) -> Result<Vec<u8>, CheckpointResolveError> {
        HubCheckpointLoader::fetch_file(self, reference, file, revision)
    }
}

/// Where the detector weights bytes a resolution returned came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DetectorWeightsOrigin {
    /// Fetched from the source during this resolution.
    Fetched,
    /// Read from the cache file an earlier resolution stored.
    Cached,
}

/// The outcome of resolving a detector-weights source: the bytes, where
/// they came from, and the source they were resolved from.
#[derive(Debug)]
pub struct DetectorWeightsOutcome {
    /// The resolved bytes.
    pub bytes: Vec<u8>,
    /// Where the bytes came from.
    pub origin: DetectorWeightsOrigin,
    /// The parsed source the bytes were resolved from.
    pub source: DetectorWeightsSource,
}

/// The single-file git fetch the detector-weights resolution delegates to:
/// gix, or a fake in tests.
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
    /// The fetch failed for another reason, named by the typed
    /// detector-weights error.
    Failed {
        /// The typed error naming the failure.
        source: DetectorWeightsError,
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

/// A git remote's refusal: the HTTP status it answered with.
#[derive(Debug, thiserror::Error)]
#[error("the git remote refused the request with HTTP status {status}")]
struct GitRefusal {
    /// The HTTP status the remote answered with.
    status: u16,
}

/// The git fetch over gix: a shallow fetch of one revision into a scratch
/// repository, and the file's blob read from the fetched commit's tree.
struct GixGitFileFetch;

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
            match fetch_git_weights_at(url, candidate, revision, path, host.as_deref()) {
                Ok(fetched) => return Ok(fetched.bytes),
                Err(GitFetchFailure::Failed {
                    source: DetectorWeightsError::GitRevisionUnknown { .. },
                }) if index + 1 < candidates.len() => {}
                Err(failure) => return Err(failure),
            }
        }
        Err(GitFetchFailure::Failed {
            source: DetectorWeightsError::GitRevisionUnknown {
                host,
                revision: revision.to_string(),
            },
        })
    }
}

/// Resolve a detector-weights source to its bytes, and say where they came
/// from.
///
/// A [`DetectorWeightsSource::Local`] file is read from disk and is never
/// cached. A [`DetectorWeightsSource::Hub`] file is fetched through the hub
/// loader's single-file fetch, whose download and cache lifecycle is the hub
/// crate's; this resolution writes no copy of its own. A
/// [`DetectorWeightsSource::Git`] file is fetched from its repository at the
/// named revision, shallowly and without a working tree: a pinned revision
/// — a full commit sha or a full tag ref — is served from the cache without
/// a network request when its cache file exists, and a moving revision — a
/// branch ref, `HEAD` or a short name — is fetched first, with a transient
/// failure answered from a cached copy when one exists and refused
/// otherwise. A [`DetectorWeightsSource::Release`] asset is fetched from the
/// GitHub releases API, unauthenticated, and is cache-first like a pinned
/// git revision.
///
/// The git and release cache files live under `cache_dir`:
/// `<cache dir>/<kind>/<host>/<owner>/<repository>/<reference>/<file>`. A
/// fetched file is stored through a temporary file created beside the cache
/// file and renamed into place once the fetch completed; a failed fetch
/// leaves nothing behind, so the next startup fetches again.
///
/// # Errors
///
/// Returns [`DetectorWeightsError`] naming the source and the failure: a
/// local read that failed, a hub fetch that failed, a git fetch that
/// failed, a release fetch that failed, or a cache store that failed.
pub fn fetch_detector_weights(
    source: &DetectorWeightsSource,
    cache_dir: &Path,
) -> Result<DetectorWeightsOutcome, DetectorWeightsError> {
    fetch_detector_weights_by(
        source,
        cache_dir,
        |reference, file, revision| {
            HubCheckpointLoader::from_env()?.fetch_file(reference, file, revision)
        },
        fetch_release_weights,
        &GixGitFileFetch,
    )
}

/// [`fetch_detector_weights`] over the hub fetch `hub` supplies, so a test
/// drives a fake hub loader in place of the hub-backed one.
///
/// # Errors
///
/// As [`fetch_detector_weights`].
pub fn fetch_detector_weights_with_hub<H: HubFileFetch + ?Sized>(
    source: &DetectorWeightsSource,
    cache_dir: &Path,
    hub: &H,
) -> Result<DetectorWeightsOutcome, DetectorWeightsError> {
    fetch_detector_weights_by(
        source,
        cache_dir,
        |reference, file, revision| hub.fetch_file(reference, file, revision),
        fetch_release_weights,
        &GixGitFileFetch,
    )
}

/// [`fetch_detector_weights`] over the release HTTP `http` supplies, so a
/// test drives a fake release client in place of the reqwest-backed one.
///
/// # Errors
///
/// As [`fetch_detector_weights`].
pub fn fetch_detector_weights_with_release(
    source: &DetectorWeightsSource,
    cache_dir: &Path,
    http: &dyn ReleaseHttp,
) -> Result<DetectorWeightsOutcome, DetectorWeightsError> {
    fetch_detector_weights_by(
        source,
        cache_dir,
        |reference, file, revision| {
            HubCheckpointLoader::from_env()?.fetch_file(reference, file, revision)
        },
        |owner, repo, tag, asset| fetch_release_weights_with(http, owner, repo, tag, asset),
        &GixGitFileFetch,
    )
}

/// [`fetch_detector_weights`] over the git fetch `git` supplies, so a test
/// drives a fake git fetch in place of the gix-backed one.
///
/// # Errors
///
/// As [`fetch_detector_weights`].
pub fn fetch_detector_weights_with_git(
    source: &DetectorWeightsSource,
    cache_dir: &Path,
    git: &dyn GitFileFetch,
) -> Result<DetectorWeightsOutcome, DetectorWeightsError> {
    fetch_detector_weights_by(
        source,
        cache_dir,
        |reference, file, revision| {
            HubCheckpointLoader::from_env()?.fetch_file(reference, file, revision)
        },
        fetch_release_weights,
        git,
    )
}

fn fetch_detector_weights_by<F, R>(
    source: &DetectorWeightsSource,
    cache_dir: &Path,
    fetch_hub: F,
    fetch_release: R,
    fetch_git: &dyn GitFileFetch,
) -> Result<DetectorWeightsOutcome, DetectorWeightsError>
where
    F: FnOnce(&str, &str, &Revision) -> Result<Vec<u8>, CheckpointResolveError>,
    R: FnOnce(&str, &str, &str, &str) -> Result<Vec<u8>, DetectorWeightsError>,
{
    let (bytes, origin) = match source {
        DetectorWeightsSource::Local(path) => (
            std::fs::read(path).map_err(|source| DetectorWeightsError::LocalRead {
                path: path.clone(),
                source,
            })?,
            DetectorWeightsOrigin::Fetched,
        ),
        DetectorWeightsSource::Hub {
            reference,
            file,
            revision,
        } => (
            fetch_hub(reference, file, revision).map_err(|source| {
                DetectorWeightsError::HubFetch {
                    reference: reference.clone(),
                    file: file.clone(),
                    source: Box::new(source),
                }
            })?,
            DetectorWeightsOrigin::Fetched,
        ),
        DetectorWeightsSource::Git {
            url,
            revision,
            path,
        } => fetch_git_weights(url, revision, path, cache_dir, fetch_git)?,
        DetectorWeightsSource::Release {
            owner,
            repo,
            tag,
            asset,
        } => fetch_release_weights_cached(owner, repo, tag, asset, cache_dir, fetch_release)?,
    };
    Ok(DetectorWeightsOutcome {
        bytes,
        origin,
        source: source.clone(),
    })
}

/// The cache file of a git source under `cache_dir`:
/// `<cache dir>/git/<host>/<owner>/<repository>/<reference>/<file>`. The
/// reference is stored as named — a commit sha, a tag ref or a branch name.
fn git_cache_file(
    url: &str,
    revision: &str,
    path: &str,
    cache_dir: &Path,
) -> Result<PathBuf, DetectorWeightsError> {
    Ok(cache_dir
        .join("git")
        .join(git_repository_key(url)?)
        .join(revision)
        .join(path))
}

/// The cache file of a release source under `cache_dir`:
/// `<cache dir>/release/<host>/<owner>/<repository>/<tag>/<asset>`.
fn release_cache_file(
    owner: &str,
    repo: &str,
    tag: &str,
    asset: &str,
    cache_dir: &Path,
) -> PathBuf {
    cache_dir
        .join("release")
        .join(RELEASE_HOST)
        .join(owner)
        .join(repo)
        .join(tag)
        .join(asset)
}

/// The cached bytes at `path`, when a cache file exists there. An absent or
/// unreadable file is a cache miss: the source is fetched again.
fn read_cached(path: &Path) -> Option<Vec<u8>> {
    std::fs::read(path).ok()
}

/// The repository segment of a git source's cache key: the URL's host and
/// port, then its path's segments, so two hosts, two ports or two
/// repositories holding the same file path never share a cache file.
///
/// `url` 2.5.9 parses a special-URL domain by passing it through IDNA and
/// rejects an empty host, but `Host::parse` accepts `..` as a domain
/// (`url-2.5.9/src/host.rs:92-119`). Refuse a host that is not a plain cache
/// component before it can be pushed into the cache key.
fn git_repository_key(url: &str) -> Result<PathBuf, DetectorWeightsError> {
    let parsed = Url::parse(url).map_err(|_| DetectorWeightsError::InvalidGitUrl {
        host: unparseable_git_host(url),
    })?;
    let host = parsed.host_str().filter(|host| !host.is_empty());
    if host.is_some_and(|host| !is_plain_component(host))
        || parsed
            .path_segments()
            .into_iter()
            .flatten()
            .any(|segment| !segment.is_empty() && !is_plain_component(segment))
    {
        return Err(DetectorWeightsError::InvalidGitReference {
            host: host.map(str::to_string),
        });
    }
    let mut key = PathBuf::new();
    if let Some(host) = host {
        match parsed.port() {
            Some(port) => key.push(format!("{host}:{port}")),
            None => key.push(host),
        }
    }
    for segment in parsed.path_segments().into_iter().flatten() {
        if !segment.is_empty() {
            if !is_plain_component(segment) {
                return Err(DetectorWeightsError::InvalidGitReference {
                    host: host.map(str::to_string),
                });
            }
            key.push(segment);
        }
    }
    Ok(key)
}

/// Store `bytes` at the cache file `path`, through a temporary file created
/// beside it and renamed into place once the bytes are whole. A failed
/// store removes the temporary file and leaves no cache file.
fn store_cached(path: &Path, bytes: Vec<u8>) -> Result<Vec<u8>, DetectorWeightsError> {
    let parent = match path.parent() {
        Some(parent) => parent.to_path_buf(),
        None => {
            return Err(DetectorWeightsError::CacheStore {
                path: path.to_path_buf(),
                source: std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "the cache file names no directory",
                ),
            });
        }
    };
    std::fs::create_dir_all(&parent).map_err(|source| DetectorWeightsError::CacheStore {
        path: path.to_path_buf(),
        source,
    })?;
    let mut file = tempfile::NamedTempFile::new_in(&parent).map_err(|source| {
        DetectorWeightsError::CacheStore {
            path: path.to_path_buf(),
            source,
        }
    })?;
    file.write_all(&bytes)
        .map_err(|source| DetectorWeightsError::CacheStore {
            path: path.to_path_buf(),
            source,
        })?;
    file.persist(path)
        .map_err(|error| DetectorWeightsError::CacheStore {
            path: path.to_path_buf(),
            source: error.error,
        })?;
    Ok(bytes)
}

/// A detector weights file fetched from a git repository, and the commit it
/// was read at.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the resolved commit is read by the network fetch test"
    )
)]
struct GitWeightsFile {
    /// The commit whose tree carries the file.
    commit: gix::ObjectId,
    /// The bytes of the file at its path in that tree.
    bytes: Vec<u8>,
}

/// Resolve a git source through its cache file.
///
/// A pinned revision — a full commit sha or a full tag ref — is cache-first:
/// when its cache file exists the cached bytes are returned without a
/// network request. A moving revision — a branch ref, `HEAD` or a short
/// name, which may name a branch — is fetched first; a transient failure
/// serves the cached copy an earlier start stored when there is one, and a
/// refusal or a transient failure with no cached copy is the typed error.
/// A fresh fetch is stored at the cache file before its bytes are returned.
fn fetch_git_weights(
    url: &str,
    revision: &str,
    path: &str,
    cache_dir: &Path,
    fetch_git: &dyn GitFileFetch,
) -> Result<(Vec<u8>, DetectorWeightsOrigin), DetectorWeightsError> {
    let cache = git_cache_file(url, revision, path, cache_dir)?;
    if git_revision_is_pinned(revision) {
        if let Some(bytes) = read_cached(&cache) {
            return Ok((bytes, DetectorWeightsOrigin::Cached));
        }
    }
    match fetch_git.fetch_file(url, revision, path) {
        Ok(bytes) => {
            let bytes = store_cached(&cache, bytes)?;
            Ok((bytes, DetectorWeightsOrigin::Fetched))
        }
        Err(GitFetchFailure::Transient { cause }) => match read_cached(&cache) {
            Some(bytes) => Ok((bytes, DetectorWeightsOrigin::Cached)),
            None => Err(DetectorWeightsError::GitUnreachable {
                host: git_host(url),
                revision: revision.to_string(),
                source: Box::new(cause),
            }),
        },
        Err(GitFetchFailure::Refused { status }) => Err(DetectorWeightsError::GitTransport {
            host: git_host(url),
            revision: revision.to_string(),
            source: Box::new(GitRefusal { status }),
        }),
        Err(GitFetchFailure::Failed { source }) => Err(source),
    }
}

/// Whether a git revision pins the file: a full 40-hex commit sha or a full
/// tag ref (`refs/tags/...`). A branch ref (`refs/heads/...`), `HEAD` and a
/// short name — which may name a branch — are moving, so they are fetched
/// before the cache is consulted.
fn git_revision_is_pinned(revision: &str) -> bool {
    gix::ObjectId::from_hex(revision.as_bytes()).is_ok() || revision.starts_with("refs/tags/")
}

/// The host a git source's URL names, when it parses and carries one; the
/// URL's userinfo part is never returned.
fn git_host(url: &str) -> Option<String> {
    Url::parse(url)
        .ok()
        .and_then(|url| url.host_str().map(str::to_string))
        .filter(|host| !host.is_empty())
}

/// Resolve a release asset through its cache file.
///
/// A release at a tag is cache-first: when the asset's cache file exists it
/// is served without a network request; otherwise the asset is fetched and
/// stored at the cache file before its bytes are returned.
fn fetch_release_weights_cached(
    owner: &str,
    repo: &str,
    tag: &str,
    asset: &str,
    cache_dir: &Path,
    fetch_release: impl FnOnce(&str, &str, &str, &str) -> Result<Vec<u8>, DetectorWeightsError>,
) -> Result<(Vec<u8>, DetectorWeightsOrigin), DetectorWeightsError> {
    let cache = release_cache_file(owner, repo, tag, asset, cache_dir);
    if let Some(bytes) = read_cached(&cache) {
        return Ok((bytes, DetectorWeightsOrigin::Cached));
    }
    let bytes = fetch_release(owner, repo, tag, asset)?;
    let bytes = store_cached(&cache, bytes)?;
    Ok((bytes, DetectorWeightsOrigin::Fetched))
}

/// The full revision specifiers a source's revision is fetched as: a full
/// object id, `HEAD` and a full ref name as written; any other name is tried
/// as a tag first and as a branch second, the order git resolves a short
/// name in.
fn git_revision_candidates(revision: &str) -> Vec<String> {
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
fn fetch_git_weights_at(
    url: &str,
    spec: &str,
    revision: &str,
    path: &str,
    host: Option<&str>,
) -> Result<GitWeightsFile, GitFetchFailure> {
    let failed = |source: DetectorWeightsError| GitFetchFailure::Failed { source };
    let scratch = tempfile::tempdir()
        .map_err(|source| failed(git_transport_error(source, host, revision)))?;
    let prepare =
        gix::prepare_clone_bare(url, scratch.path().join("weights")).map_err(|source| {
            match transport_failure(&source) {
                Some(failure) => failure,
                None => failed(DetectorWeightsError::GitUnreachable {
                    host: host.map(str::to_string),
                    revision: revision.to_string(),
                    source: Box::new(RedactedSummary::new(&source)),
                }),
            }
        })?;
    let prepare = prepare.with_revision(Some(spec.to_owned())).map_err(|_| {
        failed(DetectorWeightsError::GitRevisionUnknown {
            host: host.map(str::to_string),
            revision: revision.to_string(),
        })
    })?;
    let mut prepare = prepare.with_shallow(gix::remote::fetch::Shallow::DepthAtRemote(
        std::num::NonZeroU32::MIN,
    ));
    let interrupt = std::sync::atomic::AtomicBool::new(false);
    let (repository, _outcome) = prepare
        .fetch_only(gix::progress::Discard, &interrupt)
        .map_err(|error| match transport_failure(&error) {
            Some(failure) => failure,
            None => failed(git_fetch_error(error, host, revision)),
        })?;
    let commit = repository
        .head_commit()
        .map_err(|error| failed(git_transport_error(error, host, revision)))?;
    let commit_id = commit.id().detach();
    let tree = commit
        .tree()
        .map_err(|error| failed(git_transport_error(error, host, revision)))?;
    let entry = tree
        .lookup_entry_by_path(path)
        .map_err(|error| failed(git_transport_error(error, host, revision)))?
        .ok_or_else(|| {
            failed(DetectorWeightsError::GitPathAbsent {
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
            failed(DetectorWeightsError::GitPathAbsent {
                host: host.map(str::to_string),
                revision: revision.to_string(),
                path: path.to_string(),
            })
        })?;
    Ok(GitWeightsFile {
        commit: commit_id,
        bytes: blob.detach().data,
    })
}

/// The typed failure a failed git fetch reports: an unknown revision when
/// the remote has no such revision, an unreachable repository when the
/// transport could not connect or the URL names no repository, and a
/// transport failure otherwise.
fn git_fetch_error(error: gix::Error, host: Option<&str>, revision: &str) -> DetectorWeightsError {
    if revision_unknown(&error) {
        DetectorWeightsError::GitRevisionUnknown {
            host: host.map(str::to_string),
            revision: revision.to_string(),
        }
    } else if error.is_retryable() || error.is_not_found() {
        DetectorWeightsError::GitUnreachable {
            host: host.map(str::to_string),
            revision: revision.to_string(),
            source: Box::new(RedactedSummary::new(&error)),
        }
    } else {
        git_transport_error(error, host, revision)
    }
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
fn status_failure(status: u16) -> Option<GitFetchFailure> {
    match status {
        500 | 502 | 503 | 504 => Some(GitFetchFailure::Transient {
            cause: TransientCause::ServerStatus(status),
        }),
        401 | 403 | 404 => Some(GitFetchFailure::Refused { status }),
        _ => None,
    }
}

/// Whether the failure says the remote has no such revision: gix reports a
/// ref that is absent from the remote's ref map, and an upload-pack server
/// answers a want for an object it does not provide with a `not our ref`
/// error line.
fn revision_unknown(error: &gix::Error) -> bool {
    error.iter_errors().any(|error| {
        let text = error.to_string();
        text.contains("didn't have the requested revision") || text.contains("not our ref")
    })
}

/// A git transport failure that is neither an unknown revision nor an
/// unreachable repository.
fn git_transport_error(
    source: impl std::fmt::Display,
    host: Option<&str>,
    revision: &str,
) -> DetectorWeightsError {
    DetectorWeightsError::GitTransport {
        host: host.map(str::to_string),
        revision: revision.to_string(),
        source: Box::new(RedactedSummary::new(&source)),
    }
}

/// The GitHub releases API URL of the release `tag` of `owner/repo`.
fn release_api_url(owner: &str, repo: &str, tag: &str) -> String {
    let mut url =
        Url::parse("https://api.github.com").expect("the GitHub API base URL is a valid URL");
    url.path_segments_mut()
        .expect("the GitHub API base URL is a base URL")
        .extend(["repos", owner, repo, "releases", "tags", tag]);
    url.into()
}

/// The download URL of the asset named `asset` in a GitHub release's JSON
/// document.
///
/// The asset is matched by its exact `name`. A document that is not a JSON
/// object carrying an asset list, an asset whose download URL is not a
/// string, a release without the named asset and a release naming two assets
/// the same are typed errors.
fn release_asset_url(
    release_json: &str,
    owner: &str,
    repo: &str,
    tag: &str,
    asset: &str,
) -> Result<String, DetectorWeightsError> {
    let invalid = || DetectorWeightsError::InvalidReleaseResponse {
        owner: owner.to_string(),
        repo: repo.to_string(),
        tag: tag.to_string(),
    };
    let document: serde_json::Value = serde_json::from_str(release_json).map_err(|_| invalid())?;
    let assets = document
        .get("assets")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(invalid)?;
    let mut matching = assets
        .iter()
        .filter(|entry| entry.get("name").and_then(serde_json::Value::as_str) == Some(asset));
    let Some(entry) = matching.next() else {
        return Err(DetectorWeightsError::ReleaseAssetAbsent {
            owner: owner.to_string(),
            repo: repo.to_string(),
            tag: tag.to_string(),
            asset: asset.to_string(),
        });
    };
    if matching.next().is_some() {
        return Err(DetectorWeightsError::ReleaseAssetDuplicated {
            owner: owner.to_string(),
            repo: repo.to_string(),
            tag: tag.to_string(),
            asset: asset.to_string(),
        });
    }
    entry
        .get("browser_download_url")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string)
        .ok_or_else(invalid)
}

/// The HTTP requests a release fetch makes: the release document of the
/// GitHub releases API and the asset's bytes at its download URL.
pub trait ReleaseHttp {
    /// Fetch `url` and return its response body as text.
    fn get_json(&self, url: &str) -> Result<String, DetectorWeightsError>;
    /// Fetch `url` and return its response body as bytes.
    fn get_bytes(&self, url: &str) -> Result<Vec<u8>, DetectorWeightsError>;
}

/// The [`ReleaseHttp`] the production release fetch sends its requests
/// through: the reqwest blocking client and the coordinates its errors name.
struct ReqwestReleaseHttp<'a> {
    client: reqwest::blocking::Client,
    owner: &'a str,
    repo: &'a str,
    tag: &'a str,
    asset: &'a str,
}

impl ReleaseHttp for ReqwestReleaseHttp<'_> {
    fn get_json(&self, url: &str) -> Result<String, DetectorWeightsError> {
        let response = self.client.get(url).send().map_err(|source| {
            release_fetch_error(source, self.owner, self.repo, self.tag, self.asset)
        })?;
        let response = check_release_status(response, self.owner, self.repo, self.tag, self.asset)?;
        response.text().map_err(|source| {
            release_fetch_error(source, self.owner, self.repo, self.tag, self.asset)
        })
    }

    fn get_bytes(&self, url: &str) -> Result<Vec<u8>, DetectorWeightsError> {
        let response = self.client.get(url).send().map_err(|source| {
            release_fetch_error(source, self.owner, self.repo, self.tag, self.asset)
        })?;
        let mut response =
            check_release_status(response, self.owner, self.repo, self.tag, self.asset)?;
        let mut bytes = Vec::new();
        response.read_to_end(&mut bytes).map_err(|source| {
            release_fetch_error(source, self.owner, self.repo, self.tag, self.asset)
        })?;
        Ok(bytes)
    }
}

/// Fetch the release asset `asset` of `owner/repo`'s release at `tag` from
/// the GitHub releases API, unauthenticated.
///
/// The client keeps `reqwest`'s default redirect policy — up to ten hops —
/// and is built with `https_only(true)` so a redirect from HTTPS to HTTP is
/// refused, as the design states. It sends a `User-Agent` naming this
/// crate, which the GitHub API requires of every request. The bytes returned
/// are the asset as served; no hash is computed here.
fn fetch_release_weights(
    owner: &str,
    repo: &str,
    tag: &str,
    asset: &str,
) -> Result<Vec<u8>, DetectorWeightsError> {
    let client = reqwest::blocking::Client::builder()
        .https_only(true)
        .user_agent(concat!("colcheia/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|source| release_fetch_error(source, owner, repo, tag, asset))?;
    let http = ReqwestReleaseHttp {
        client,
        owner,
        repo,
        tag,
        asset,
    };
    fetch_release_weights_with(&http, owner, repo, tag, asset)
}

/// The release fetch over its HTTP seam: the releases document, the named
/// asset's exact name, its download URL and the asset's bytes.
fn fetch_release_weights_with(
    http: &dyn ReleaseHttp,
    owner: &str,
    repo: &str,
    tag: &str,
    asset: &str,
) -> Result<Vec<u8>, DetectorWeightsError> {
    let release_json = http.get_json(&release_api_url(owner, repo, tag))?;
    let download_url = release_asset_url(&release_json, owner, repo, tag, asset)?;
    http.get_bytes(&download_url)
}

/// `response` when its status is a success; the typed refusal naming the
/// status otherwise.
fn check_release_status(
    response: reqwest::blocking::Response,
    owner: &str,
    repo: &str,
    tag: &str,
    asset: &str,
) -> Result<reqwest::blocking::Response, DetectorWeightsError> {
    let status = response.status();
    if status.is_success() {
        Ok(response)
    } else {
        Err(DetectorWeightsError::ReleaseStatus {
            owner: owner.to_string(),
            repo: repo.to_string(),
            tag: tag.to_string(),
            asset: asset.to_string(),
            status: status.as_u16(),
        })
    }
}

/// The typed failure of a release request that did not complete.
fn release_fetch_error(
    source: impl std::error::Error + Send + Sync + 'static,
    owner: &str,
    repo: &str,
    tag: &str,
    asset: &str,
) -> DetectorWeightsError {
    DetectorWeightsError::ReleaseFetch {
        owner: owner.to_string(),
        repo: repo.to_string(),
        tag: tag.to_string(),
        asset: asset.to_string(),
        source: Box::new(source),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        fetch_detector_weights, fetch_detector_weights_with_hub,
        fetch_detector_weights_with_release, fetch_git_weights_at, fetch_release_weights,
        git_cache_file, git_revision_candidates, git_transport_error,
        parse_detector_weights_source, release_api_url, release_asset_url, release_cache_file,
        status_failure, DetectorWeightsOrigin, DetectorWeightsSource, GitFetchFailure,
        GitFileFetch, GixGitFileFetch, ReleaseHttp, TransientCause,
    };
    use crate::checkpoint::Revision;
    use crate::checkpoints::test_support::FakeHubLoader;
    use crate::error::DetectorWeightsError;
    use std::collections::HashMap;
    use std::path::Path;
    use url::Url;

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
    fn a_git_revision_with_a_parent_component_is_refused_at_parse() {
        for reference in [
            "git+https://h/o/r#../../etc:x",
            "git+https://h/o/r#refs/tags/../../x:weights.onnx",
        ] {
            let error = parse_detector_weights_source(reference, None)
                .expect_err("a revision with a parent component is refused");
            assert!(matches!(
                error,
                DetectorWeightsError::InvalidGitReference { ref host }
                    if host.as_deref() == Some("h")
            ));
        }
    }

    #[test]
    fn a_release_tag_with_a_parent_component_is_refused_at_parse() {
        let error = parse_detector_weights_source("release:owner/repo#../x:weights.onnx", None)
            .expect_err("a tag with a parent component is refused");
        assert!(matches!(
            error,
            DetectorWeightsError::InvalidReleaseReference { .. }
        ));
    }

    #[test]
    fn a_git_reference_with_a_host_that_is_not_a_plain_component_is_refused() {
        let error = parse_detector_weights_source("git+https://../o/r#main:weights.onnx", None)
            .expect_err("a host with a parent component is refused");
        assert!(matches!(
            error,
            DetectorWeightsError::InvalidGitReference { ref host }
                if host.as_deref() == Some("..")
        ));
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

    #[test]
    fn a_local_weights_file_resolves_to_its_bytes_and_is_not_cached() {
        let directory = tempfile::tempdir().expect("a temporary directory");
        let weights = directory.path().join("silero_vad_v6.onnx");
        std::fs::write(&weights, b"local-weights").expect("the local fixture writes");
        let cache = directory.path().join("cache");

        let source = DetectorWeightsSource::Local(weights);
        let outcome = fetch_detector_weights(&source, &cache).expect("the local file resolves");

        assert_eq!(outcome.bytes, b"local-weights");
        assert_eq!(outcome.origin, DetectorWeightsOrigin::Fetched);
        assert_eq!(outcome.source.kind(), "local");
        assert!(!cache.exists(), "a local read writes no cache entry");
    }

    #[test]
    fn a_hub_weights_file_is_fetched_through_the_hub_loader_and_leaves_no_copy() {
        let directory = tempfile::tempdir().expect("a temporary directory");
        let cache = directory.path().join("cache");
        let revision = Revision::Pinned(REVISION.to_string());
        let hub = FakeHubLoader::serving(
            "SYSTRAN/silero-vad",
            "silero_vad_v6.onnx",
            revision.clone(),
            b"hub-weights".to_vec(),
        );
        let source = DetectorWeightsSource::Hub {
            reference: "SYSTRAN/silero-vad".to_string(),
            file: "silero_vad_v6.onnx".to_string(),
            revision,
        };

        let outcome =
            fetch_detector_weights_with_hub(&source, &cache, &hub).expect("the hub file resolves");

        assert_eq!(outcome.bytes, b"hub-weights");
        assert_eq!(outcome.origin, DetectorWeightsOrigin::Fetched);
        assert!(
            !cache.exists(),
            "the hub form writes no second copy in this project's cache"
        );
    }

    #[test]
    fn a_failed_hub_fetch_leaves_no_file_in_the_cache_directory() {
        let directory = tempfile::tempdir().expect("a temporary directory");
        let cache = directory.path().join("cache");
        std::fs::create_dir_all(&cache).expect("the cache directory exists");
        let hub = FakeHubLoader::refusing();
        let source = DetectorWeightsSource::Hub {
            reference: "SYSTRAN/silero-vad".to_string(),
            file: "silero_vad_v6.onnx".to_string(),
            revision: Revision::Pinned(REVISION.to_string()),
        };

        let error = fetch_detector_weights_with_hub(&source, &cache, &hub)
            .expect_err("the refused fetch is an error");

        assert!(matches!(error, DetectorWeightsError::HubFetch { .. }));
        assert_eq!(
            std::fs::read_dir(&cache)
                .expect("the cache directory reads")
                .count(),
            0,
            "a failed fetch leaves nothing behind"
        );

        let served = FakeHubLoader::serving(
            "SYSTRAN/silero-vad",
            "silero_vad_v6.onnx",
            Revision::Pinned(REVISION.to_string()),
            b"hub-weights".to_vec(),
        );
        let outcome = fetch_detector_weights_with_hub(&source, &cache, &served)
            .expect("the next attempt fetches again");
        assert_eq!(outcome.bytes, b"hub-weights");
    }

    #[test]
    fn a_missing_local_weights_file_leaves_no_file_in_the_cache_directory() {
        let directory = tempfile::tempdir().expect("a temporary directory");
        let cache = directory.path().join("cache");
        std::fs::create_dir_all(&cache).expect("the cache directory exists");
        let source = DetectorWeightsSource::Local(directory.path().join("absent.onnx"));

        let error =
            fetch_detector_weights(&source, &cache).expect_err("the missing file is refused");

        assert!(matches!(error, DetectorWeightsError::LocalRead { .. }));
        assert_eq!(
            std::fs::read_dir(&cache)
                .expect("the cache directory reads")
                .count(),
            0,
            "a failed read leaves nothing behind"
        );
    }

    const RELEASE_DOCUMENT: &str = r#"{
        "tag_name": "v1.2.1",
        "assets": [
            {
                "name": "config.json",
                "browser_download_url": "https://github.com/example/detector/releases/download/v1.2.1/config.json"
            },
            {
                "name": "silero_vad_v6.onnx",
                "browser_download_url": "https://github.com/example/detector/releases/download/v1.2.1/silero_vad_v6.onnx"
            }
        ]
    }"#;

    /// The release HTTP the tests drive in place of reqwest: a map from URL
    /// to a canned JSON document, bytes response, HTTP status or failed
    /// request.
    struct FakeReleaseHttp {
        owner: String,
        repo: String,
        tag: String,
        asset: String,
        responses: HashMap<String, FakeReleaseResponse>,
    }

    /// One canned response of [`FakeReleaseHttp`].
    enum FakeReleaseResponse {
        /// A success response carrying this release document.
        Json(String),
        /// A success response carrying these asset bytes.
        Bytes(Vec<u8>),
        /// A refusal carrying this HTTP status.
        Status(u16),
        /// A request that fails before a response arrives.
        Failure,
    }

    impl FakeReleaseHttp {
        /// A fake answering the release `source` names, with no responses
        /// yet.
        fn serving(source: &DetectorWeightsSource) -> Self {
            let DetectorWeightsSource::Release {
                owner,
                repo,
                tag,
                asset,
            } = source
            else {
                panic!("the fake release HTTP serves a release source");
            };
            Self {
                owner: owner.clone(),
                repo: repo.clone(),
                tag: tag.clone(),
                asset: asset.clone(),
                responses: HashMap::new(),
            }
        }

        /// Answer `url` with the JSON release document `document`.
        fn json(mut self, url: &str, document: &str) -> Self {
            self.responses.insert(
                url.to_string(),
                FakeReleaseResponse::Json(document.to_string()),
            );
            self
        }

        /// Answer `url` with the asset bytes `bytes`.
        fn bytes(mut self, url: &str, bytes: impl Into<Vec<u8>>) -> Self {
            self.responses
                .insert(url.to_string(), FakeReleaseResponse::Bytes(bytes.into()));
            self
        }

        /// Answer `url` with HTTP status `status`.
        fn status(mut self, url: &str, status: u16) -> Self {
            self.responses
                .insert(url.to_string(), FakeReleaseResponse::Status(status));
            self
        }

        /// Fail the request to `url`.
        fn failure(mut self, url: &str) -> Self {
            self.responses
                .insert(url.to_string(), FakeReleaseResponse::Failure);
            self
        }

        /// The canned response `url` names.
        fn response(&self, url: &str) -> &FakeReleaseResponse {
            self.responses
                .get(url)
                .unwrap_or_else(|| panic!("no fake release response for {url}"))
        }

        /// The typed status error naming this fake's release and `status`.
        fn status_error(&self, status: u16) -> DetectorWeightsError {
            DetectorWeightsError::ReleaseStatus {
                owner: self.owner.clone(),
                repo: self.repo.clone(),
                tag: self.tag.clone(),
                asset: self.asset.clone(),
                status,
            }
        }

        /// The typed fetch error naming this fake's release.
        fn fetch_error(&self) -> DetectorWeightsError {
            DetectorWeightsError::ReleaseFetch {
                owner: self.owner.clone(),
                repo: self.repo.clone(),
                tag: self.tag.clone(),
                asset: self.asset.clone(),
                source: Box::new(std::io::Error::other("the fake release request failed")),
            }
        }
    }

    impl ReleaseHttp for FakeReleaseHttp {
        fn get_json(&self, url: &str) -> Result<String, DetectorWeightsError> {
            match self.response(url) {
                FakeReleaseResponse::Json(document) => Ok(document.clone()),
                FakeReleaseResponse::Status(status) => Err(self.status_error(*status)),
                FakeReleaseResponse::Failure => Err(self.fetch_error()),
                FakeReleaseResponse::Bytes(_) => {
                    panic!("the fake release response for {url} is not JSON")
                }
            }
        }

        fn get_bytes(&self, url: &str) -> Result<Vec<u8>, DetectorWeightsError> {
            match self.response(url) {
                FakeReleaseResponse::Bytes(bytes) => Ok(bytes.clone()),
                FakeReleaseResponse::Status(status) => Err(self.status_error(*status)),
                FakeReleaseResponse::Failure => Err(self.fetch_error()),
                FakeReleaseResponse::Json(_) => {
                    panic!("the fake release response for {url} is not bytes")
                }
            }
        }
    }

    #[test]
    fn a_release_document_yields_the_named_assets_download_url() {
        let url = release_asset_url(
            RELEASE_DOCUMENT,
            "example",
            "detector",
            "v1.2.1",
            "silero_vad_v6.onnx",
        )
        .expect("the named asset is in the document");

        assert_eq!(
            url,
            "https://github.com/example/detector/releases/download/v1.2.1/silero_vad_v6.onnx"
        );
    }

    #[test]
    fn a_release_document_without_the_named_asset_is_refused() {
        let error = release_asset_url(
            RELEASE_DOCUMENT,
            "example",
            "detector",
            "v1.2.1",
            "other.onnx",
        )
        .expect_err("the named asset is absent from the document");

        assert!(matches!(
            error,
            DetectorWeightsError::ReleaseAssetAbsent { ref asset, .. } if asset == "other.onnx"
        ));
    }

    #[test]
    fn a_release_document_naming_two_assets_the_same_is_refused() {
        let duplicated = r#"{
            "assets": [
                {"name": "weights.onnx", "browser_download_url": "https://example.com/one"},
                {"name": "weights.onnx", "browser_download_url": "https://example.com/two"}
            ]
        }"#;

        let error = release_asset_url(duplicated, "example", "detector", "v1.2.1", "weights.onnx")
            .expect_err("two assets share the name");

        assert!(matches!(
            error,
            DetectorWeightsError::ReleaseAssetDuplicated { ref asset, .. } if asset == "weights.onnx"
        ));
    }

    #[test]
    fn a_release_response_without_an_asset_list_is_refused() {
        let error = release_asset_url(
            r#"{"message": "Not Found"}"#,
            "example",
            "detector",
            "v1.2.1",
            "weights.onnx",
        )
        .expect_err("the document is not a release with an asset list");

        assert!(matches!(
            error,
            DetectorWeightsError::InvalidReleaseResponse { .. }
        ));
    }

    #[test]
    fn a_release_api_url_encodes_the_tag() {
        assert_eq!(
            release_api_url("example", "detector", "release/1.0"),
            "https://api.github.com/repos/example/detector/releases/tags/release%2F1.0"
        );
    }

    /// The release source naming `asset` in `example/detector`'s tag
    /// `v1.2.1` release, the fixture [`RELEASE_DOCUMENT`] describes.
    fn release_source(asset: &str) -> DetectorWeightsSource {
        DetectorWeightsSource::Release {
            owner: "example".to_string(),
            repo: "detector".to_string(),
            tag: "v1.2.1".to_string(),
            asset: asset.to_string(),
        }
    }

    #[test]
    fn a_release_asset_found_yields_its_bytes_through_the_cache_path() {
        let directory = tempfile::tempdir().expect("a temporary directory");
        let cache = directory.path().join("cache");
        let source = release_source("silero_vad_v6.onnx");
        let http = FakeReleaseHttp::serving(&source)
            .json(
                "https://api.github.com/repos/example/detector/releases/tags/v1.2.1",
                RELEASE_DOCUMENT,
            )
            .bytes(
                "https://github.com/example/detector/releases/download/v1.2.1/silero_vad_v6.onnx",
                b"release-weights".to_vec(),
            );

        let outcome = fetch_detector_weights_with_release(&source, &cache, &http)
            .expect("the release asset resolves");

        assert_eq!(outcome.bytes, b"release-weights");
        assert_eq!(outcome.origin, DetectorWeightsOrigin::Fetched);
        assert_eq!(
            std::fs::read(
                cache
                    .join("release")
                    .join("github.com")
                    .join("example")
                    .join("detector")
                    .join("v1.2.1")
                    .join("silero_vad_v6.onnx")
            )
            .expect("the cache file holds the bytes"),
            b"release-weights"
        );
        assert_eq!(
            std::fs::read_dir(
                cache
                    .join("release")
                    .join("github.com")
                    .join("example")
                    .join("detector")
                    .join("v1.2.1")
            )
            .expect("the release cache directory reads")
            .count(),
            1,
            "only the cache file remains; no temporary file lingers"
        );
    }

    #[test]
    fn an_absent_release_asset_is_the_typed_not_found() {
        let directory = tempfile::tempdir().expect("a temporary directory");
        let cache = directory.path().join("cache");
        let source = release_source("absent.onnx");
        let http = FakeReleaseHttp::serving(&source).json(
            "https://api.github.com/repos/example/detector/releases/tags/v1.2.1",
            RELEASE_DOCUMENT,
        );

        let error = fetch_detector_weights_with_release(&source, &cache, &http)
            .expect_err("the release has no asset named absent.onnx");

        assert!(matches!(
            error,
            DetectorWeightsError::ReleaseAssetAbsent {
                ref owner,
                ref repo,
                ref tag,
                ref asset,
            } if owner == "example"
                && repo == "detector"
                && tag == "v1.2.1"
                && asset == "absent.onnx"
        ));
    }

    #[test]
    fn a_duplicated_release_asset_name_is_the_typed_error() {
        let directory = tempfile::tempdir().expect("a temporary directory");
        let cache = directory.path().join("cache");
        let source = release_source("weights.onnx");
        let duplicated = r#"{
            "assets": [
                {"name": "weights.onnx", "browser_download_url": "https://example.com/one"},
                {"name": "weights.onnx", "browser_download_url": "https://example.com/two"}
            ]
        }"#;
        let http = FakeReleaseHttp::serving(&source).json(
            "https://api.github.com/repos/example/detector/releases/tags/v1.2.1",
            duplicated,
        );

        let error = fetch_detector_weights_with_release(&source, &cache, &http)
            .expect_err("two assets share the name");

        assert!(matches!(
            error,
            DetectorWeightsError::ReleaseAssetDuplicated { ref asset, .. }
                if asset == "weights.onnx"
        ));
    }

    #[test]
    fn a_release_404_is_the_typed_status_error() {
        let directory = tempfile::tempdir().expect("a temporary directory");
        let cache = directory.path().join("cache");
        let source = release_source("silero_vad_v6.onnx");
        let http = FakeReleaseHttp::serving(&source).status(
            "https://api.github.com/repos/example/detector/releases/tags/v1.2.1",
            404,
        );

        let error = fetch_detector_weights_with_release(&source, &cache, &http)
            .expect_err("the missing release answers 404");

        assert!(matches!(
            error,
            DetectorWeightsError::ReleaseStatus {
                ref owner,
                ref repo,
                ref tag,
                ref asset,
                status: 404,
            } if owner == "example"
                && repo == "detector"
                && tag == "v1.2.1"
                && asset == "silero_vad_v6.onnx"
        ));
    }

    #[test]
    fn a_release_403_is_the_typed_status_error() {
        let directory = tempfile::tempdir().expect("a temporary directory");
        let cache = directory.path().join("cache");
        let source = release_source("silero_vad_v6.onnx");
        let http = FakeReleaseHttp::serving(&source)
            .json(
                "https://api.github.com/repos/example/detector/releases/tags/v1.2.1",
                RELEASE_DOCUMENT,
            )
            .status(
                "https://github.com/example/detector/releases/download/v1.2.1/silero_vad_v6.onnx",
                403,
            );

        let error = fetch_detector_weights_with_release(&source, &cache, &http)
            .expect_err("the refused asset download answers 403");

        assert!(matches!(
            error,
            DetectorWeightsError::ReleaseStatus {
                ref owner,
                ref repo,
                ref tag,
                ref asset,
                status: 403,
            } if owner == "example"
                && repo == "detector"
                && tag == "v1.2.1"
                && asset == "silero_vad_v6.onnx"
        ));
    }

    #[test]
    fn a_failed_release_download_leaves_nothing_in_the_cache_directory() {
        let directory = tempfile::tempdir().expect("a temporary directory");
        let cache = directory.path().join("cache");
        std::fs::create_dir_all(&cache).expect("the cache directory exists");
        let source = release_source("silero_vad_v6.onnx");
        let http = FakeReleaseHttp::serving(&source)
            .json(
                "https://api.github.com/repos/example/detector/releases/tags/v1.2.1",
                RELEASE_DOCUMENT,
            )
            .failure(
                "https://github.com/example/detector/releases/download/v1.2.1/silero_vad_v6.onnx",
            );

        let error = fetch_detector_weights_with_release(&source, &cache, &http)
            .expect_err("the failed download is refused");

        assert!(matches!(error, DetectorWeightsError::ReleaseFetch { .. }));
        assert_eq!(
            std::fs::read_dir(&cache)
                .expect("the cache directory reads")
                .count(),
            0,
            "a failed download leaves nothing behind"
        );
    }

    #[test]
    fn a_git_directory_that_is_not_a_repository_is_refused() {
        let directory = tempfile::tempdir().expect("a temporary directory");
        let cache = tempfile::tempdir().expect("a temporary cache directory");
        let url =
            Url::from_directory_path(directory.path()).expect("the directory forms a file URL");
        let source = DetectorWeightsSource::Git {
            url: url.to_string(),
            revision: REVISION.to_string(),
            path: "weights.onnx".to_string(),
        };

        let error = fetch_detector_weights(&source, cache.path())
            .expect_err("a directory that is not a git repository cannot be fetched");

        assert!(
            matches!(error, DetectorWeightsError::GitUnreachable { .. }),
            "{error}"
        );
        assert_eq!(
            std::fs::read_dir(cache.path())
                .expect("the cache directory reads")
                .count(),
            0,
            "a failed fetch leaves nothing in the cache"
        );
    }

    #[test]
    fn a_git_weights_file_at_a_missing_path_is_refused() {
        let repository = tempfile::tempdir().expect("a temporary directory");
        let (url, revision) = git_weights_repository(repository.path());
        let cache = tempfile::tempdir().expect("a temporary cache directory");
        let source = DetectorWeightsSource::Git {
            url,
            revision,
            path: "absent.onnx".to_string(),
        };

        let error = fetch_detector_weights(&source, cache.path())
            .expect_err("a path that names no file in the fetched tree is refused");

        assert!(
            matches!(error, DetectorWeightsError::GitPathAbsent { .. }),
            "{error}"
        );
        assert_eq!(
            std::fs::read_dir(cache.path())
                .expect("the cache directory reads")
                .count(),
            0,
            "a failed fetch leaves nothing in the cache"
        );
    }

    #[test]
    fn a_git_revision_the_repository_does_not_have_is_refused() {
        let repository = tempfile::tempdir().expect("a temporary directory");
        let (url, _) = git_weights_repository(repository.path());
        let cache = tempfile::tempdir().expect("a temporary cache directory");
        let source = DetectorWeightsSource::Git {
            url,
            revision: "no-such-tag".to_string(),
            path: "weights.onnx".to_string(),
        };

        let error = fetch_detector_weights(&source, cache.path())
            .expect_err("a revision the repository does not have is refused");

        assert!(
            matches!(error, DetectorWeightsError::GitRevisionUnknown { .. }),
            "{error}"
        );
    }

    #[test]
    fn a_git_commit_the_repository_does_not_have_is_refused() {
        let repository = tempfile::tempdir().expect("a temporary directory");
        let (url, _) = git_weights_repository(repository.path());
        let cache = tempfile::tempdir().expect("a temporary cache directory");
        let source = DetectorWeightsSource::Git {
            url,
            revision: "0000000000000000000000000000000000000001".to_string(),
            path: "weights.onnx".to_string(),
        };

        let error = fetch_detector_weights(&source, cache.path())
            .expect_err("a commit the repository does not have is refused");

        assert!(
            matches!(error, DetectorWeightsError::GitRevisionUnknown { .. }),
            "{error}"
        );
    }

    #[test]
    fn a_git_weights_file_resolves_to_its_bytes_and_is_cached() {
        let repository = tempfile::tempdir().expect("a temporary directory");
        let (url, revision) = git_weights_repository(repository.path());
        let cache = tempfile::tempdir().expect("a temporary cache directory");
        let cached = cache
            .path()
            .join("git")
            .join(
                repository
                    .path()
                    .strip_prefix("/")
                    .expect("the repository sits under the root"),
            )
            .join(&revision)
            .join("weights.onnx");
        let source = DetectorWeightsSource::Git {
            url,
            revision,
            path: "weights.onnx".to_string(),
        };

        let outcome = fetch_detector_weights(&source, cache.path()).expect("the git file resolves");

        assert_eq!(outcome.bytes, b"git-weights");
        assert_eq!(outcome.origin, DetectorWeightsOrigin::Fetched);
        assert_eq!(
            std::fs::read(&cached).expect("the cache file holds the bytes"),
            b"git-weights"
        );
        assert_eq!(
            std::fs::read_dir(cached.parent().expect("the cache file has a directory"))
                .expect("the cache file's directory reads")
                .count(),
            1,
            "only the cache file remains; no temporary file lingers"
        );
    }

    #[test]
    fn a_git_cache_key_names_its_host_and_repository() {
        let cache = Path::new("cache");

        assert_eq!(
            git_cache_file(
                "https://example.com/owner/repo",
                REVISION,
                "nested/weights.onnx",
                cache
            )
            .expect("the repository key is valid"),
            cache
                .join("git")
                .join("example.com")
                .join("owner")
                .join("repo")
                .join(REVISION)
                .join("nested/weights.onnx")
        );
        assert!(git_cache_file(
            "https://example.com/owner/repo",
            REVISION,
            "nested/weights.onnx",
            cache
        )
        .expect("the repository key is valid")
        .starts_with(cache));
        assert_eq!(
            git_cache_file(
                "https://example.com/owner/repo",
                "refs/tags/v1.2.1",
                "weights.onnx",
                cache
            )
            .expect("the repository key is valid"),
            cache
                .join("git")
                .join("example.com")
                .join("owner")
                .join("repo")
                .join("refs")
                .join("tags")
                .join("v1.2.1")
                .join("weights.onnx")
        );
        assert_ne!(
            git_cache_file(
                "https://example.com/owner/repo",
                REVISION,
                "nested/weights.onnx",
                cache
            )
            .expect("the repository key is valid"),
            git_cache_file(
                "https://other.example/owner/repo",
                REVISION,
                "nested/weights.onnx",
                cache
            )
            .expect("the repository key is valid")
        );
    }

    #[test]
    fn cache_paths_for_accepted_sources_stay_within_root() {
        let root = Path::new("/cache");
        let hostile_references = [
            "git+https://h/o/r#../../etc:x",
            "git+https://h/o/r#refs/tags/../../x:weights.onnx",
            "git+https://h/o/r#main:../weights.onnx",
            "release:owner/repo#../x:weights.onnx",
            "git+https://../o/r#main:weights.onnx",
        ];
        for reference in hostile_references {
            if let Ok(source) = parse_detector_weights_source(reference, None) {
                let cache_path = match source {
                    DetectorWeightsSource::Git {
                        url,
                        revision,
                        path,
                    } => git_cache_file(&url, &revision, &path, root)
                        .expect("accepted git references have a valid repository key"),
                    DetectorWeightsSource::Release {
                        owner,
                        repo,
                        tag,
                        asset,
                    } => release_cache_file(&owner, &repo, &tag, &asset, root),
                    DetectorWeightsSource::Hub { .. } | DetectorWeightsSource::Local(_) => {
                        panic!("hostile remote reference has a remote source")
                    }
                };
                assert!(cache_path.starts_with(root), "{reference}: {cache_path:?}");
            }
        }

        let git_references = [
            (
                "https://example.com/owner/repo",
                REVISION,
                "nested/weights.onnx",
            ),
            (
                "https://example.com:8443/owner/repo",
                "main",
                "weights.onnx",
            ),
            ("https://example.com/./owner/repo", REVISION, "weights.onnx"),
        ];
        for (url, revision, path) in git_references {
            let source =
                parse_detector_weights_source(&format!("git+{url}#{revision}:{path}"), None)
                    .expect("each git reference has plain cache components");
            let DetectorWeightsSource::Git {
                url,
                revision,
                path,
            } = source
            else {
                panic!("the parsed source is git");
            };
            assert!(git_cache_file(&url, &revision, &path, root)
                .expect("the repository key is valid")
                .starts_with(root));
        }

        let release_references = [
            ("owner", "repo", "v1.2.1", "weights.onnx"),
            ("owner", "repo", "release/2026-12", "nested/weights.onnx"),
        ];
        for (owner, repo, tag, asset) in release_references {
            let source = parse_detector_weights_source(
                &format!("release:{owner}/{repo}#{tag}:{asset}"),
                None,
            )
            .expect("each release reference has plain cache components");
            let DetectorWeightsSource::Release {
                owner,
                repo,
                tag,
                asset,
            } = source
            else {
                panic!("the parsed source is a release");
            };
            assert!(release_cache_file(&owner, &repo, &tag, &asset, root).starts_with(root));
        }
    }

    #[test]
    fn two_git_repositories_holding_the_same_path_cache_two_files() {
        let first = tempfile::tempdir().expect("a temporary directory");
        let second = tempfile::tempdir().expect("a temporary directory");
        let (first_url, first_revision) = git_weights_repository(first.path());
        let (second_url, second_revision) = git_weights_repository(second.path());
        let cache = tempfile::tempdir().expect("a temporary cache directory");
        let first_source = DetectorWeightsSource::Git {
            url: first_url,
            revision: first_revision,
            path: "weights.onnx".to_string(),
        };
        let second_source = DetectorWeightsSource::Git {
            url: second_url,
            revision: second_revision,
            path: "weights.onnx".to_string(),
        };

        fetch_detector_weights(&first_source, cache.path()).expect("the first git file resolves");
        fetch_detector_weights(&second_source, cache.path()).expect("the second git file resolves");

        let cached = files_under(&cache.path().join("git"));
        assert_eq!(cached.len(), 2, "each repository keys its own cache file");
        assert!(
            cached.iter().all(|file| file.ends_with("weights.onnx")),
            "{cached:?}"
        );
    }

    #[test]
    fn two_git_endpoints_differing_only_by_port_cache_two_files() {
        let directory = tempfile::tempdir().expect("a temporary cache directory");

        assert_eq!(
            git_cache_file(
                "https://example.com:8443/owner/repo",
                REVISION,
                "weights.onnx",
                directory.path()
            )
            .expect("the repository key is valid"),
            directory
                .path()
                .join("git")
                .join("example.com:8443")
                .join("owner")
                .join("repo")
                .join(REVISION)
                .join("weights.onnx")
        );
        assert_ne!(
            git_cache_file(
                "https://example.com/owner/repo",
                REVISION,
                "weights.onnx",
                directory.path()
            )
            .expect("the repository key is valid"),
            git_cache_file(
                "https://example.com:8443/owner/repo",
                REVISION,
                "weights.onnx",
                directory.path()
            )
            .expect("the repository key is valid")
        );
        assert_ne!(
            git_cache_file(
                "https://example.com:8443/owner/repo",
                REVISION,
                "weights.onnx",
                directory.path()
            )
            .expect("the repository key is valid"),
            git_cache_file(
                "https://example.com:9443/owner/repo",
                REVISION,
                "weights.onnx",
                directory.path()
            )
            .expect("the repository key is valid")
        );
    }

    /// Every file under `directory`, recursively.
    fn files_under(directory: &Path) -> Vec<std::path::PathBuf> {
        let mut files = Vec::new();
        for entry in std::fs::read_dir(directory).expect("the cache directory reads") {
            let path = entry.expect("the cache entry reads").path();
            if path.is_dir() {
                files.extend(files_under(&path));
            } else {
                files.push(path);
            }
        }
        files
    }

    #[test]
    fn the_transport_status_classification_reads_the_transient_set_and_the_refusals() {
        for status in [500, 502, 503, 504] {
            assert!(
                matches!(
                    status_failure(status),
                    Some(GitFetchFailure::Transient {
                        cause: TransientCause::ServerStatus(reported),
                    }) if reported == status
                ),
                "HTTP {status} is a transient failure"
            );
        }
        for status in [401, 403, 404] {
            assert!(
                matches!(
                    status_failure(status),
                    Some(GitFetchFailure::Refused { status: reported }) if reported == status
                ),
                "HTTP {status} is a refusal"
            );
        }
        assert!(status_failure(400).is_none());
        assert!(status_failure(501).is_none());
    }

    #[test]
    fn a_git_error_source_carries_no_credentialed_url() {
        let source = "credentials for https://user:secret@example.com/owner/repo were rejected";
        let error =
            git_transport_error(std::io::Error::other(source), Some("example.com"), REVISION);
        let chain = format!(
            "{error} / {}",
            std::error::Error::source(&error).expect("a source is attached")
        );

        assert!(!chain.contains("user:secret"), "{chain}");
        assert!(chain.contains("https://example.com/owner/repo"), "{chain}");
    }

    #[test]
    fn a_git_revision_names_its_full_specifiers() {
        assert_eq!(
            git_revision_candidates(REVISION),
            vec![REVISION.to_string()]
        );
        assert_eq!(git_revision_candidates("HEAD"), vec!["HEAD".to_string()]);
        assert_eq!(
            git_revision_candidates("refs/tags/v1.2.1"),
            vec!["refs/tags/v1.2.1".to_string()]
        );
        assert_eq!(
            git_revision_candidates("v1.2.1"),
            vec![
                "refs/tags/v1.2.1".to_string(),
                "refs/heads/v1.2.1".to_string()
            ]
        );
    }

    #[test]
    #[ignore = "network: fetches the measured detector weights file from its upstream git repository"]
    fn a_git_weights_file_is_fetched_at_the_upstream_tag() {
        let fetched = fetch_git_weights_at(
            "https://github.com/SYSTRAN/faster-whisper",
            "refs/tags/v1.2.1",
            "v1.2.1",
            "faster_whisper/assets/silero_vad_v6.onnx",
            Some("github.com"),
        )
        .expect("the upstream weights file is fetched");

        println!("resolved commit {}", fetched.commit);
        assert_eq!(fetched.commit.to_string(), REVISION);
        assert_eq!(fetched.bytes.len(), 1_245_151);

        let bytes = GixGitFileFetch
            .fetch_file(
                "https://github.com/SYSTRAN/faster-whisper",
                "v1.2.1",
                "faster_whisper/assets/silero_vad_v6.onnx",
            )
            .expect("the upstream weights file is fetched by the gix fetch");
        assert_eq!(bytes.len(), 1_245_151);
    }

    #[test]
    #[ignore = "network: fetches a release asset from the GitHub releases API"]
    fn a_release_asset_is_fetched_from_a_github_release() {
        let fetched = fetch_release_weights("jqlang", "jq", "jq-1.7.1", "jq-linux-amd64")
            .expect("the release asset is fetched");

        assert_eq!(fetched.len(), 2_319_424);
        assert!(fetched.starts_with(b"\x7fELF"));
    }

    /// Write a bare git repository holding `weights.onnx` in a single commit
    /// and return its `file://` URL and the commit's hex id.
    fn git_weights_repository(directory: &Path) -> (String, String) {
        let repository = gix::init_bare(directory).expect("the fixture repository initializes");
        let blob = repository
            .write_blob(b"git-weights")
            .expect("the fixture blob writes");
        let tree = gix::objs::Tree {
            entries: vec![gix::objs::tree::Entry {
                mode: gix::objs::tree::EntryKind::Blob.into(),
                filename: "weights.onnx".into(),
                oid: blob.detach(),
            }],
        };
        let tree = repository
            .write_object(&tree)
            .expect("the fixture tree writes");
        let signature = gix::actor::SignatureRef {
            name: "detector".into(),
            email: "detector@example.com".into(),
            time: "0 +0000",
        };
        let commit = repository
            .commit_as(
                signature,
                signature,
                "refs/heads/main",
                "weights",
                tree,
                None::<gix::ObjectId>,
            )
            .expect("the fixture commit writes");
        let url = Url::from_directory_path(directory).expect("the fixture path forms a file URL");
        (url.to_string(), commit.detach().to_string())
    }

    #[test]
    fn a_source_names_its_kind_host_repository_and_revision() {
        let local = DetectorWeightsSource::Local(Path::new("weights.onnx").to_path_buf());
        assert_eq!(local.kind(), "local");
        assert_eq!(local.host(), None);
        assert_eq!(local.repository(), None);
        assert_eq!(local.revision(), None);

        let hub = parse_detector_weights_source("SYSTRAN/faster-whisper:silero_vad_v6.onnx", None)
            .expect("a hub reference parses");
        assert_eq!(hub.kind(), "hub");
        assert_eq!(hub.host(), None);
        assert_eq!(hub.repository().as_deref(), Some("SYSTRAN/faster-whisper"));
        assert_eq!(hub.revision().as_deref(), Some("latest"));

        let credentialled = format!(
            "git+https://user:secret-token@github.com/SYSTRAN/faster-whisper#{REVISION}:faster_whisper/assets/silero_vad_v6.onnx"
        );
        let git = parse_detector_weights_source(&credentialled, None)
            .expect("a credentialed git reference parses");
        assert_eq!(git.kind(), "git");
        assert_eq!(git.host().as_deref(), Some("github.com"));
        assert_eq!(git.repository().as_deref(), Some("SYSTRAN/faster-whisper"));
        assert_eq!(git.revision().as_deref(), Some(REVISION));
        for field in [git.host(), git.repository(), git.revision()]
            .into_iter()
            .flatten()
        {
            assert!(
                !field.contains("user"),
                "the field carries no userinfo: {field}"
            );
            assert!(
                !field.contains("secret-token"),
                "the field carries no credentials: {field}"
            );
        }

        let release = parse_detector_weights_source(
            "release:SYSTRAN/faster-whisper#v1.2.1:silero_vad_v6.onnx",
            None,
        )
        .expect("a release reference parses");
        assert_eq!(release.kind(), "release");
        assert_eq!(release.host().as_deref(), Some("github.com"));
        assert_eq!(
            release.repository().as_deref(),
            Some("SYSTRAN/faster-whisper")
        );
        assert_eq!(release.revision().as_deref(), Some("v1.2.1"));
    }
}
