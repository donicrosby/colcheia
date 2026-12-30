//! The voice-activity detector's weights source: the source type and the
//! grammar a reference is written in.
//!
//! The weights variable accepts a local file path or a remote reference in one
//! of three forms — a hub reference (`org/name:file@<revision>`, the suffix
//! optional), a git reference (`git+<url>#<revision>:<path>`), or a release
//! reference (`release:<owner>/<repo>#<tag>:<asset>`). Parsing a reference
//! yields a [`DetectorWeightsSource`]; [`fetch_detector_weights`] resolves a
//! source to its bytes and stores them in the weights cache.

use std::path::{Path, PathBuf};

use url::{Host, Url};

use crate::checkpoint::Revision;
use crate::checkpoints::cache::{cache_file_for, read_cached, store_cached, CopyOrigin};
use crate::checkpoints::git::{
    git_host, git_revision_is_pinned, GitFetchFailure, GitFileError, GitFileFetch, GixGitFileFetch,
};
use crate::checkpoints::home::{is_plain_component, parse_reference, validate_file_name};
use crate::checkpoints::hub::HubCheckpointLoader;
use crate::checkpoints::release::{
    release_api_url, release_asset_url, release_fetch_error, ReleaseAssetError, ReleaseHttp,
    ReqwestReleaseHttp,
};
use crate::error::{CheckpointResolveError, DetectorWeightsError};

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
/// A remote reference carries its revision in the reference itself: a hub
/// reference adds an optional `@<revision>` suffix, a git reference puts the
/// revision in its fragment, and a release reference names its tag. A local
/// path carries no revision.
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
) -> Result<DetectorWeightsSource, DetectorWeightsError> {
    if let Some(rest) = reference.strip_prefix("release:") {
        return parse_release(rest, reference);
    }
    if let Some(rest) = reference.strip_prefix("git+") {
        return parse_git(rest);
    }
    if let Some(result) = parse_hub(reference) {
        return result;
    }
    if Path::new(reference).is_file() {
        return Ok(DetectorWeightsSource::Local(PathBuf::from(reference)));
    }
    Err(unrecognized(reference))
}

/// Parse `org/name:file` or `org/name:file@<revision>`; `None` when the
/// repository part is not an `org/name` pair, leaving the value to the
/// local-file and unrecognized branches.
///
/// The file part splits at its last `@`: the revision is everything after
/// it, the file name may contain `@`, and a revision containing `@` is
/// impossible by construction. An empty revision after the last `@` is a
/// malformed hub reference.
fn parse_hub(reference: &str) -> Option<Result<DetectorWeightsSource, DetectorWeightsError>> {
    let (repository, file_and_revision) = reference.split_once(':')?;
    parse_reference(repository).ok()?;
    let invalid = || DetectorWeightsError::InvalidHubReference {
        reference: reference.to_string(),
    };
    let (file, revision) = match file_and_revision.rsplit_once('@') {
        Some((_, "")) => return Some(Err(invalid())),
        Some((file, revision)) => (file, Revision::Pinned(revision.to_string())),
        None => (file_and_revision, Revision::Latest),
    };
    if validate_file_name(file).is_err() {
        return Some(Err(invalid()));
    }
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
fn parse_git(rest: &str) -> Result<DetectorWeightsSource, DetectorWeightsError> {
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
    if fragment_revision.is_empty() {
        return Err(DetectorWeightsError::MissingGitRevision { host });
    }
    let revision = fragment_revision.to_string();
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
pub type DetectorWeightsOrigin = CopyOrigin;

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

/// A git remote's refusal: the HTTP status it answered with.
#[derive(Debug, thiserror::Error)]
#[error("the git remote refused the request with HTTP status {status}")]
struct GitRefusal {
    /// The HTTP status the remote answered with.
    status: u16,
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
    R: FnOnce(&str, &str, &str, &str) -> Result<Vec<u8>, ReleaseAssetError>,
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
    let repository_key = git_repository_key(url)?;
    Ok(cache_dir.join(cache_file_for("git", &repository_key, revision, path)))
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
    let repository_key = PathBuf::from(RELEASE_HOST).join(owner).join(repo);
    cache_dir.join(cache_file_for("release", &repository_key, tag, asset))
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
            key.push(segment);
        }
    }
    Ok(key)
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
) -> Result<(Vec<u8>, CopyOrigin), DetectorWeightsError> {
    let cache = git_cache_file(url, revision, path, cache_dir)?;
    if git_revision_is_pinned(revision) {
        if let Some(bytes) = read_cached(&cache) {
            return Ok((bytes, CopyOrigin::Cached));
        }
    }
    match fetch_git.fetch_file(url, revision, path) {
        Ok(bytes) => {
            let bytes = store_cached(&cache, bytes)?;
            Ok((bytes, CopyOrigin::Fetched))
        }
        Err(GitFetchFailure::Transient { cause }) => match read_cached(&cache) {
            Some(bytes) => Ok((bytes, CopyOrigin::Cached)),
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
        Err(GitFetchFailure::Failed { source }) => Err(match source {
            GitFileError::RevisionUnknown { host, revision } => {
                DetectorWeightsError::GitRevisionUnknown { host, revision }
            }
            GitFileError::PathAbsent {
                host,
                revision,
                path,
            } => DetectorWeightsError::GitPathAbsent {
                host,
                revision,
                path,
            },
            GitFileError::Transport {
                host,
                revision,
                source,
            } => DetectorWeightsError::GitTransport {
                host,
                revision,
                source,
            },
            GitFileError::Unreachable {
                host,
                revision,
                source,
            } => DetectorWeightsError::GitUnreachable {
                host,
                revision,
                source,
            },
        }),
    }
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
    fetch_release: impl FnOnce(&str, &str, &str, &str) -> Result<Vec<u8>, ReleaseAssetError>,
) -> Result<(Vec<u8>, CopyOrigin), DetectorWeightsError> {
    let cache = release_cache_file(owner, repo, tag, asset, cache_dir);
    if let Some(bytes) = read_cached(&cache) {
        return Ok((bytes, CopyOrigin::Cached));
    }
    let bytes = fetch_release(owner, repo, tag, asset)?;
    let bytes = store_cached(&cache, bytes)?;
    Ok((bytes, CopyOrigin::Fetched))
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
) -> Result<Vec<u8>, ReleaseAssetError> {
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
) -> Result<Vec<u8>, ReleaseAssetError> {
    let release_json = http.get_json(&release_api_url(owner, repo, tag))?;
    let download_url = release_asset_url(&release_json, owner, repo, tag, asset)?;
    http.get_bytes(&download_url)
}

#[cfg(test)]
mod tests {
    use super::{
        fetch_detector_weights, fetch_detector_weights_with_hub,
        fetch_detector_weights_with_release, fetch_release_weights, git_cache_file,
        git_repository_key, parse_detector_weights_source, release_api_url, release_asset_url,
        release_cache_file, DetectorWeightsOrigin, DetectorWeightsSource, GitFetchFailure,
        GitFileFetch, GixGitFileFetch, ReleaseAssetError, ReleaseHttp,
    };
    use crate::checkpoint::Revision;
    use crate::checkpoints::git::{
        fetch_git_file_at, fetch_phase_failure, git_revision_candidates, git_transport_error,
        status_failure, unreachable_or_transport, GitFileError, TransientCause,
    };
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
            let error = parse_detector_weights_source(reference)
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
        let source = parse_detector_weights_source(&reference).expect("a git reference parses");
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
            parse_detector_weights_source(&format!("git+{url}#{REVISION}:models/vad.onnx"))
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
            let error = parse_detector_weights_source(&malformed)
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
        let error =
            parse_detector_weights_source(&format!("git+not a url#{REVISION}:models/vad.onnx"))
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
            let error = parse_detector_weights_source(&reference)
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
            let error = parse_detector_weights_source(reference)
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
        let error = parse_detector_weights_source("release:owner/repo#../x:weights.onnx")
            .expect_err("a tag with a parent component is refused");
        assert!(matches!(
            error,
            DetectorWeightsError::InvalidReleaseReference { .. }
        ));
    }

    #[test]
    fn a_git_reference_with_a_host_that_is_not_a_plain_component_is_refused() {
        let error = parse_detector_weights_source("git+https://../o/r#main:weights.onnx")
            .expect_err("a host with a parent component is refused");
        assert!(matches!(
            error,
            DetectorWeightsError::InvalidGitReference { ref host }
                if host.as_deref() == Some("..")
        ));
    }

    #[test]
    fn a_git_url_path_segment_that_is_not_a_plain_component_is_refused_at_parse() {
        // `url` 2.5.9 removes a `.` or `..` path segment while parsing — the
        // reference `git+https://example.com/o/../r` parses to path `/r` — so
        // the non-plain segment the validation sees is one that survives
        // parsing, such as a leading hyphen.
        for reference in [
            "git+https://example.com/-o/r#main:weights.onnx",
            "git+https://example.com/o/-r#main:weights.onnx",
        ] {
            let error = parse_detector_weights_source(reference)
                .expect_err("a URL path segment that is not a plain component is refused");
            assert!(
                matches!(
                    error,
                    DetectorWeightsError::InvalidGitReference { ref host }
                        if host.as_deref() == Some("example.com")
                ),
                "{reference}: {error:?}"
            );
            assert!(error.to_string().contains("example.com"), "{error}");
            assert!(!error.to_string().contains(reference), "{error}");
        }
    }

    #[test]
    fn a_git_url_path_segment_that_is_not_a_plain_component_is_refused_at_the_repository_key() {
        let error = git_repository_key("https://example.com/-o/r")
            .expect_err("a URL path segment that is not a plain component is refused");
        assert!(
            matches!(
                error,
                DetectorWeightsError::InvalidGitReference { ref host }
                    if host.as_deref() == Some("example.com")
            ),
            "{error:?}"
        );
    }

    #[test]
    fn a_git_reference_with_an_unsafe_path_is_refused_naming_the_host() {
        let error = parse_detector_weights_source(&format!(
            "git+https://github.com/SYSTRAN/faster-whisper#{REVISION}:../weights.onnx"
        ))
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
            parse_detector_weights_source("SYSTRAN/silero-vad:silero_vad_v6.onnx")
                .expect("a hub reference without a revision parses"),
            DetectorWeightsSource::Hub {
                reference: "SYSTRAN/silero-vad".to_string(),
                file: "silero_vad_v6.onnx".to_string(),
                revision: Revision::Latest,
            }
        );
        assert_eq!(
            parse_detector_weights_source("SYSTRAN/silero-vad:silero_vad_v6.onnx@v1.2.1")
                .expect("a hub reference with a tag revision parses"),
            DetectorWeightsSource::Hub {
                reference: "SYSTRAN/silero-vad".to_string(),
                file: "silero_vad_v6.onnx".to_string(),
                revision: Revision::Pinned("v1.2.1".to_string()),
            }
        );
        assert_eq!(
            parse_detector_weights_source(&format!(
                "SYSTRAN/silero-vad:silero_vad_v6.onnx@{REVISION}"
            ))
            .expect("a hub reference with a commit revision parses"),
            DetectorWeightsSource::Hub {
                reference: "SYSTRAN/silero-vad".to_string(),
                file: "silero_vad_v6.onnx".to_string(),
                revision: Revision::Pinned(REVISION.to_string()),
            }
        );
    }

    #[test]
    fn a_hub_file_name_may_carry_an_at_and_the_revision_follows_the_last_one() {
        assert_eq!(
            parse_detector_weights_source("SYSTRAN/silero-vad:weights@v1.onnx@v1.2.1")
                .expect("the reference splits at its last @"),
            DetectorWeightsSource::Hub {
                reference: "SYSTRAN/silero-vad".to_string(),
                file: "weights@v1.onnx".to_string(),
                revision: Revision::Pinned("v1.2.1".to_string()),
            }
        );
    }

    #[test]
    fn malformed_hub_references_are_refused_naming_the_value() {
        for reference in [
            "SYSTRAN/silero-vad:",
            "SYSTRAN/silero-vad:..",
            "SYSTRAN/silero-vad:../weights.onnx",
            "SYSTRAN/silero-vad:weights.onnx@",
        ] {
            let error = parse_detector_weights_source(reference)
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
        let source =
            parse_detector_weights_source(&reference).expect("an existing file parses as local");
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
        let error = parse_detector_weights_source(&reference)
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
        let error =
            parse_detector_weights_source(&reference).expect_err("a directory is not a source");
        assert!(
            matches!(error, DetectorWeightsError::UnrecognizedReference { .. }),
            "{error:?}"
        );
    }

    #[test]
    fn a_value_matching_no_form_is_refused_naming_the_value() {
        for reference in ["", "weights.onnx", "org/name", "weightsonnx"] {
            let error = parse_detector_weights_source(reference)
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
        let error = parse_detector_weights_source(reference)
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
    fn a_hub_reference_carries_its_inline_revision_into_the_hub_fetch() {
        let directory = tempfile::tempdir().expect("a temporary directory");
        let cache = directory.path().join("cache");

        let pinned = FakeHubLoader::serving(
            "SYSTRAN/silero-vad",
            "silero_vad_v6.onnx",
            Revision::Pinned(REVISION.to_string()),
            b"pinned-weights".to_vec(),
        );
        let source = parse_detector_weights_source(&format!(
            "SYSTRAN/silero-vad:silero_vad_v6.onnx@{REVISION}"
        ))
        .expect("a hub reference with a revision parses");
        let outcome = fetch_detector_weights_with_hub(&source, &cache, &pinned)
            .expect("the pinned revision reaches the hub fetch");
        assert_eq!(outcome.bytes, b"pinned-weights");

        let tagged = FakeHubLoader::serving(
            "SYSTRAN/silero-vad",
            "silero_vad_v6.onnx",
            Revision::Pinned("v1.2.1".to_string()),
            b"tagged-weights".to_vec(),
        );
        let source = parse_detector_weights_source("SYSTRAN/silero-vad:silero_vad_v6.onnx@v1.2.1")
            .expect("a hub reference with a tag parses");
        let outcome = fetch_detector_weights_with_hub(&source, &cache, &tagged)
            .expect("the tag revision reaches the hub fetch");
        assert_eq!(outcome.bytes, b"tagged-weights");

        let latest = FakeHubLoader::serving(
            "SYSTRAN/silero-vad",
            "silero_vad_v6.onnx",
            Revision::Latest,
            b"latest-weights".to_vec(),
        );
        let source = parse_detector_weights_source("SYSTRAN/silero-vad:silero_vad_v6.onnx")
            .expect("a hub reference without a revision parses");
        let outcome = fetch_detector_weights_with_hub(&source, &cache, &latest)
            .expect("an omitted revision reaches the hub fetch as latest");
        assert_eq!(outcome.bytes, b"latest-weights");
    }

    #[test]
    fn a_failed_hub_fetch_leaves_no_file_in_the_cache_directory() {
        let directory = tempfile::tempdir().expect("a temporary directory");
        let cache = directory.path().join("cache");
        std::fs::create_dir_all(&cache).expect("the cache directory exists");
        let source = DetectorWeightsSource::Hub {
            reference: "SYSTRAN/silero-vad".to_string(),
            file: "silero_vad_v6.onnx".to_string(),
            revision: Revision::Pinned(REVISION.to_string()),
        };
        let hub = FakeHubLoader::failing("the fake hub request failed");

        let error = fetch_detector_weights_with_hub(&source, &cache, &hub)
            .expect_err("the failed hub request is an error");

        assert!(matches!(error, DetectorWeightsError::HubFetch { .. }));
        assert!(
            error.to_string().ends_with("the fake hub request failed"),
            "{error}"
        );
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
    fn a_hub_fetch_display_includes_its_client_error() {
        let error = DetectorWeightsError::HubFetch {
            reference: "example/model".to_string(),
            file: "weights.onnx".to_string(),
            source: Box::new(crate::error::CheckpointResolveError::FetchFailed {
                reference: "example/model".to_string(),
                revision: REVISION.to_string(),
                home: std::path::PathBuf::from("model-home"),
                source: Box::new(std::io::Error::other("the fake hub request failed")),
            }),
        };

        assert!(
            error.to_string().ends_with("the fake hub request failed"),
            "{error}"
        );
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
        fn status_error(&self, status: u16) -> ReleaseAssetError {
            ReleaseAssetError::Status {
                owner: self.owner.clone(),
                repo: self.repo.clone(),
                tag: self.tag.clone(),
                asset: self.asset.clone(),
                status,
            }
        }

        /// The typed fetch error naming this fake's release.
        fn fetch_error(&self) -> ReleaseAssetError {
            ReleaseAssetError::Fetch {
                owner: self.owner.clone(),
                repo: self.repo.clone(),
                tag: self.tag.clone(),
                asset: self.asset.clone(),
                source: Box::new(std::io::Error::other("the fake release request failed")),
            }
        }
    }

    impl ReleaseHttp for FakeReleaseHttp {
        fn get_json(&self, url: &str) -> Result<String, ReleaseAssetError> {
            match self.response(url) {
                FakeReleaseResponse::Json(document) => Ok(document.clone()),
                FakeReleaseResponse::Status(status) => Err(self.status_error(*status)),
                FakeReleaseResponse::Failure => Err(self.fetch_error()),
                FakeReleaseResponse::Bytes(_) => {
                    panic!("the fake release response for {url} is not JSON")
                }
            }
        }

        fn get_bytes(&self, url: &str) -> Result<Vec<u8>, ReleaseAssetError> {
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
            ReleaseAssetError::AssetAbsent { ref asset, .. } if asset == "other.onnx"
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
            ReleaseAssetError::AssetDuplicated { ref asset, .. } if asset == "weights.onnx"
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

        assert!(matches!(error, ReleaseAssetError::InvalidResponse { .. }));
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
            DetectorWeightsError::ReleaseAsset(ReleaseAssetError::AssetAbsent {
                ref owner,
                ref repo,
                ref tag,
                ref asset,
            }) if owner == "example"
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
            DetectorWeightsError::ReleaseAsset(ReleaseAssetError::AssetDuplicated {
                ref asset,
                ..
            }) if asset == "weights.onnx"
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
            DetectorWeightsError::ReleaseAsset(ReleaseAssetError::Status {
                ref owner,
                ref repo,
                ref tag,
                ref asset,
                status: 404,
            }) if owner == "example"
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
            DetectorWeightsError::ReleaseAsset(ReleaseAssetError::Status {
                ref owner,
                ref repo,
                ref tag,
                ref asset,
                status: 403,
            }) if owner == "example"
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

        assert!(matches!(
            error,
            DetectorWeightsError::ReleaseAsset(ReleaseAssetError::Fetch { .. })
        ));
        assert!(
            error
                .to_string()
                .ends_with("the fake release request failed"),
            "{error}"
        );
        assert_eq!(
            std::fs::read_dir(&cache)
                .expect("the cache directory reads")
                .count(),
            0,
            "a failed download leaves nothing behind"
        );
    }

    #[test]
    fn a_release_fetch_display_includes_its_client_error() {
        let error = DetectorWeightsError::ReleaseAsset(ReleaseAssetError::Fetch {
            owner: "example".to_string(),
            repo: "detector".to_string(),
            tag: "v1.2.1".to_string(),
            asset: "weights.onnx".to_string(),
            source: Box::new(std::io::Error::other("the fake release request failed")),
        });

        assert!(
            error
                .to_string()
                .ends_with("the fake release request failed"),
            "{error}"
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
    fn a_git_ref_name_the_repository_does_not_have_is_refused() {
        let repository = tempfile::tempdir().expect("a temporary directory");
        let (url, _) = git_weights_repository(repository.path());
        let cache = tempfile::tempdir().expect("a temporary cache directory");
        let source = DetectorWeightsSource::Git {
            url,
            revision: "refs/heads/no-such-branch".to_string(),
            path: "weights.onnx".to_string(),
        };

        let error = fetch_detector_weights(&source, cache.path())
            .expect_err("a ref name the repository does not have is refused");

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
            "{error}: {error:#?}"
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

    /// `path` with every `.` dropped and every `..` resolved against the
    /// component before it, so a path that climbs out of the cache root no
    /// longer compares as underneath it.
    fn normalized(path: &Path) -> std::path::PathBuf {
        use std::path::Component;
        let mut normalized = std::path::PathBuf::new();
        for component in path.components() {
            match component {
                Component::CurDir => {}
                Component::ParentDir => {
                    normalized.pop();
                }
                component => normalized.push(component.as_os_str()),
            }
        }
        normalized
    }

    #[test]
    fn cache_paths_for_accepted_sources_stay_within_root() {
        let root = Path::new("/cache");
        let hostile_references = [
            "git+https://h/o/r#../../etc:x",
            "git+https://h/o/r#../../../../../../x:weights.onnx",
            "git+https://h/o/r#refs/tags/../../x:weights.onnx",
            "git+https://h/o/r#main:../weights.onnx",
            "release:owner/repo#../x:weights.onnx",
            "release:owner/repo#../../../../../../x:weights.onnx",
            "git+https://example.com/o/../r#main:weights.onnx",
            "git+https://../o/r#main:weights.onnx",
        ];
        for reference in hostile_references {
            if let Ok(source) = parse_detector_weights_source(reference) {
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
                assert!(
                    normalized(&cache_path).starts_with(root),
                    "{reference}: {cache_path:?}"
                );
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
            let source = parse_detector_weights_source(&format!("git+{url}#{revision}:{path}"))
                .expect("each git reference has plain cache components");
            let DetectorWeightsSource::Git {
                url,
                revision,
                path,
            } = source
            else {
                panic!("the parsed source is git");
            };
            assert!(normalized(
                &git_cache_file(&url, &revision, &path, root).expect("the repository key is valid")
            )
            .starts_with(root));
        }

        let release_references = [
            ("owner", "repo", "v1.2.1", "weights.onnx"),
            ("owner", "repo", "release/2026-12", "nested/weights.onnx"),
        ];
        for (owner, repo, tag, asset) in release_references {
            let source =
                parse_detector_weights_source(&format!("release:{owner}/{repo}#{tag}:{asset}"))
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
            assert!(
                normalized(&release_cache_file(&owner, &repo, &tag, &asset, root))
                    .starts_with(root)
            );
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
    fn a_failed_fetch_phase_classifies_a_full_id_refusal_without_reading_its_text() {
        let refused = gix::Error::from_error(std::io::Error::other(
            "the remote refused the pack for an object it does not have",
        ));
        let failure = fetch_phase_failure(refused, Some("example.com"), REVISION, true);
        assert!(
            matches!(
                failure,
                GitFetchFailure::Failed {
                    source: GitFileError::RevisionUnknown { .. }
                }
            ),
            "{failure:?}"
        );

        let timed_out = gix::Error::from_error(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            "the request timed out",
        ));
        let failure = fetch_phase_failure(timed_out, Some("example.com"), REVISION, true);
        assert!(
            matches!(
                failure,
                GitFetchFailure::Transient {
                    cause: TransientCause::Timeout
                }
            ),
            "{failure:?}"
        );
    }

    #[test]
    fn a_failed_handshake_maps_a_retryable_failure_to_unreachable_and_another_to_transport() {
        let failed = gix::Error::from_error(std::io::Error::other(
            "the server closed the connection mid-ref-advertisement",
        ));
        let error = unreachable_or_transport(&failed, Some("example.com"), REVISION);
        assert!(matches!(error, GitFileError::Transport { .. }), "{error:?}");

        let retryable =
            gix::error::retryable("the remote asked to retry the request").retryable_error();
        let error = unreachable_or_transport(&retryable, Some("example.com"), REVISION);
        assert!(
            matches!(error, GitFileError::Unreachable { .. }),
            "{error:?}"
        );
    }

    #[test]
    fn a_git_error_source_carries_no_credentialed_url() {
        let source = "credentials for https://user:secret@example.com/owner/repo were rejected";
        let file_error =
            git_transport_error(std::io::Error::other(source), Some("example.com"), REVISION);
        let error = DetectorWeightsError::GitTransport {
            host: Some("example.com".to_string()),
            revision: REVISION.to_string(),
            source: Box::new(file_error),
        };
        let chain = format!(
            "{error} / {}",
            std::error::Error::source(&error).expect("a source is attached")
        );

        assert!(!chain.contains("user:secret"), "{chain}");
        assert!(!error.to_string().contains("user:secret"), "{error}");
        assert!(chain.contains("https://example.com/owner/repo"), "{chain}");
        assert!(error.to_string().ends_with("were rejected"), "{error}");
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
        let fetched = fetch_git_file_at(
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

        let hub = parse_detector_weights_source("SYSTRAN/faster-whisper:silero_vad_v6.onnx")
            .expect("a hub reference parses");
        assert_eq!(hub.kind(), "hub");
        assert_eq!(hub.host(), None);
        assert_eq!(hub.repository().as_deref(), Some("SYSTRAN/faster-whisper"));
        assert_eq!(hub.revision().as_deref(), Some("latest"));

        let credentialled = format!(
            "git+https://user:secret-token@github.com/SYSTRAN/faster-whisper#{REVISION}:faster_whisper/assets/silero_vad_v6.onnx"
        );
        let git = parse_detector_weights_source(&credentialled)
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
