//! Host tests for the detector-weights cache: a pinned source reads the
//! cache before the network, a moving source falls back to the cache only on
//! a transient failure, the local form writes no cache entry, and the hub
//! form writes no second copy in this project's cache.

use std::cell::Cell;
use std::path::{Path, PathBuf};

use colcheia_executor::{
    fetch_detector_weights_with_git, fetch_detector_weights_with_hub,
    fetch_detector_weights_with_release, CheckpointResolveError, DetectorWeightsError,
    DetectorWeightsOrigin, DetectorWeightsSource, GitFetchFailure, GitFileFetch, HubFileFetch,
    ReleaseAssetError, ReleaseHttp, Revision, TransientCause,
};

const REVISION: &str = "65882eee9f5cdbeeb2d877f1131d48cf241b327d";
const URL: &str = "https://example.com/owner/repo";
const PATH: &str = "faster_whisper/assets/silero_vad_v6.onnx";

/// The git source of `URL` at `revision`, reading [`PATH`].
fn git_source(revision: &str) -> DetectorWeightsSource {
    DetectorWeightsSource::Git {
        url: URL.to_string(),
        revision: revision.to_string(),
        path: PATH.to_string(),
    }
}

/// The cache file a git source is stored at under `cache`:
/// `<cache>/git/<host>/<repository>/<reference>/<file>`.
fn git_cache_path(
    cache: &Path,
    host: &str,
    repository: &str,
    reference: &str,
    file: &str,
) -> PathBuf {
    let mut path = cache.join("git").join(host);
    for segment in repository.split('/') {
        path = path.join(segment);
    }
    path.join(reference).join(file)
}

/// The cache file a release source is stored at under `cache`:
/// `<cache>/release/<host>/<owner>/<repository>/<tag>/<asset>`.
fn release_cache_path(cache: &Path, owner: &str, repo: &str, tag: &str, asset: &str) -> PathBuf {
    cache
        .join("release")
        .join("github.com")
        .join(owner)
        .join(repo)
        .join(tag)
        .join(asset)
}

/// Write `bytes` at `path`, creating the directories above it.
fn write_file(path: &Path, bytes: &[u8]) {
    std::fs::create_dir_all(path.parent().expect("the cache file has a directory"))
        .expect("the cache directory is created");
    std::fs::write(path, bytes).expect("the cache file writes");
}

/// A scripted git fetch: answers every call with its scripted outcome and
/// counts the calls it was asked to serve.
struct FakeGitFetch {
    outcome: FakeGitOutcome,
    calls: Cell<usize>,
}

/// One scripted outcome of [`FakeGitFetch`].
enum FakeGitOutcome {
    /// The bytes the fetch returns.
    Bytes(Vec<u8>),
    /// The failure the fetch returns.
    Failure(FakeFailure),
}

/// The failure a [`FakeGitFetch`] scripts. [`GitFetchFailure`] carries an
/// owned error and is not copyable, so the fake holds the parts and builds
/// the value on each call.
#[derive(Clone, Copy)]
enum FakeFailure {
    /// A transient failure of the given cause.
    Transient(TransientCause),
    /// A refusal with the given HTTP status.
    Refused(u16),
}

impl FakeGitFetch {
    /// A fake whose fetch returns `bytes`.
    fn serving(bytes: impl Into<Vec<u8>>) -> Self {
        Self {
            outcome: FakeGitOutcome::Bytes(bytes.into()),
            calls: Cell::new(0),
        }
    }

    /// A fake whose fetch fails with `failure`.
    fn failing(failure: FakeFailure) -> Self {
        Self {
            outcome: FakeGitOutcome::Failure(failure),
            calls: Cell::new(0),
        }
    }

    /// How many fetches the fake was asked for.
    fn calls(&self) -> usize {
        self.calls.get()
    }
}

impl GitFileFetch for FakeGitFetch {
    fn fetch_file(
        &self,
        _url: &str,
        _revision: &str,
        _path: &str,
    ) -> Result<Vec<u8>, GitFetchFailure> {
        self.calls.set(self.calls.get() + 1);
        match &self.outcome {
            FakeGitOutcome::Bytes(bytes) => Ok(bytes.clone()),
            FakeGitOutcome::Failure(FakeFailure::Transient(cause)) => {
                Err(GitFetchFailure::Transient { cause: *cause })
            }
            FakeGitOutcome::Failure(FakeFailure::Refused(status)) => {
                Err(GitFetchFailure::Refused { status: *status })
            }
        }
    }
}

/// A hub fetch that serves one file from memory and refuses every other
/// fetch.
struct FakeHubFetch {
    bytes: Vec<u8>,
}

impl HubFileFetch for FakeHubFetch {
    fn fetch_file(
        &self,
        _reference: &str,
        _file: &str,
        _revision: &Revision,
    ) -> Result<Vec<u8>, CheckpointResolveError> {
        Ok(self.bytes.clone())
    }
}

/// A release HTTP that fails the test on any request: a cache hit makes no
/// request at all.
struct PanickingReleaseHttp;

impl ReleaseHttp for PanickingReleaseHttp {
    fn get_json(&self, url: &str) -> Result<String, ReleaseAssetError> {
        panic!("a cached release asset makes no request: {url}");
    }

    fn get_bytes(&self, url: &str) -> Result<Vec<u8>, ReleaseAssetError> {
        panic!("a cached release asset makes no request: {url}");
    }
}

#[test]
fn a_pinned_git_source_with_a_cached_copy_makes_no_fetch() {
    let cache = tempfile::tempdir().expect("a temporary cache directory");
    let cached = git_cache_path(cache.path(), "example.com", "owner/repo", REVISION, PATH);
    write_file(&cached, b"cached-git-weights");
    let source = git_source(REVISION);
    let git = FakeGitFetch::failing(FakeFailure::Refused(404));

    let outcome = fetch_detector_weights_with_git(&source, cache.path(), &git)
        .expect("the pinned source is served from the cache");

    assert_eq!(
        git.calls(),
        0,
        "a pinned source reads the cache before the network"
    );
    assert_eq!(outcome.bytes, b"cached-git-weights");
    assert_eq!(outcome.origin, DetectorWeightsOrigin::Cached);
    assert_eq!(outcome.source.kind(), "git");
    assert_eq!(outcome.source.host().as_deref(), Some("example.com"));
    assert_eq!(outcome.source.repository().as_deref(), Some("owner/repo"));
    assert_eq!(outcome.source.revision().as_deref(), Some(REVISION));
}

#[test]
fn a_git_tag_ref_with_a_cached_copy_makes_no_fetch() {
    let cache = tempfile::tempdir().expect("a temporary cache directory");
    let cached = git_cache_path(
        cache.path(),
        "example.com",
        "owner/repo",
        "refs/tags/v1.2.1",
        PATH,
    );
    write_file(&cached, b"cached-tag-weights");
    let source = git_source("refs/tags/v1.2.1");
    let git = FakeGitFetch::failing(FakeFailure::Refused(404));

    let outcome = fetch_detector_weights_with_git(&source, cache.path(), &git)
        .expect("the tag ref is served from the cache");

    assert_eq!(
        git.calls(),
        0,
        "a tag ref reads the cache before the network"
    );
    assert_eq!(outcome.bytes, b"cached-tag-weights");
    assert_eq!(outcome.origin, DetectorWeightsOrigin::Cached);
    assert_eq!(
        outcome.source.revision().as_deref(),
        Some("refs/tags/v1.2.1")
    );
}

#[test]
fn a_pinned_git_source_with_no_cached_copy_fetches_and_stores_the_cache_file() {
    let cache = tempfile::tempdir().expect("a temporary cache directory");
    let source = git_source(REVISION);
    let git = FakeGitFetch::serving(b"fetched-git-weights".to_vec());

    let outcome = fetch_detector_weights_with_git(&source, cache.path(), &git)
        .expect("the pinned source is fetched");

    assert_eq!(git.calls(), 1);
    assert_eq!(outcome.bytes, b"fetched-git-weights");
    assert_eq!(outcome.origin, DetectorWeightsOrigin::Fetched);
    let cached = git_cache_path(cache.path(), "example.com", "owner/repo", REVISION, PATH);
    assert_eq!(
        std::fs::read(&cached).expect("the cache file holds the fetched bytes"),
        b"fetched-git-weights"
    );
    assert_eq!(
        std::fs::read_dir(cached.parent().expect("the cache file has a directory"))
            .expect("the reference cache directory reads")
            .count(),
        1,
        "only the cache file remains; no temporary file lingers"
    );
}

#[test]
fn a_branch_source_serves_the_cached_copy_on_a_transient_failure() {
    let cache = tempfile::tempdir().expect("a temporary cache directory");
    let cached = git_cache_path(cache.path(), "example.com", "owner/repo", "main", PATH);
    write_file(&cached, b"cached-branch-weights");
    let source = git_source("main");
    let git = FakeGitFetch::failing(FakeFailure::Transient(TransientCause::Connect));

    let outcome = fetch_detector_weights_with_git(&source, cache.path(), &git)
        .expect("the cached copy is served on a transient failure");

    assert_eq!(git.calls(), 1, "a branch source is network-first");
    assert_eq!(outcome.bytes, b"cached-branch-weights");
    assert_eq!(outcome.origin, DetectorWeightsOrigin::Cached);
    assert_eq!(outcome.source.kind(), "git");
    assert_eq!(outcome.source.host().as_deref(), Some("example.com"));
    assert_eq!(outcome.source.repository().as_deref(), Some("owner/repo"));
    assert_eq!(outcome.source.revision().as_deref(), Some("main"));
}

#[test]
fn a_branch_source_serves_the_cached_copy_after_a_503_response() {
    let cache = tempfile::tempdir().expect("a temporary cache directory");
    let cached = git_cache_path(cache.path(), "example.com", "owner/repo", "main", PATH);
    write_file(&cached, b"cached-branch-weights");
    let source = git_source("main");
    let git = FakeGitFetch::failing(FakeFailure::Transient(TransientCause::ServerStatus(503)));

    let outcome = fetch_detector_weights_with_git(&source, cache.path(), &git)
        .expect("the cached copy is served after a 503 response");

    assert_eq!(git.calls(), 1, "a branch source is network-first");
    assert_eq!(outcome.bytes, b"cached-branch-weights");
    assert_eq!(outcome.origin, DetectorWeightsOrigin::Cached);
}

#[test]
fn a_refused_branch_source_is_the_typed_error_and_serves_nothing() {
    let cache = tempfile::tempdir().expect("a temporary cache directory");
    let cached = git_cache_path(cache.path(), "example.com", "owner/repo", "main", PATH);
    write_file(&cached, b"cached-branch-weights");
    let source = git_source("main");
    let git = FakeGitFetch::failing(FakeFailure::Refused(404));

    let error = fetch_detector_weights_with_git(&source, cache.path(), &git)
        .expect_err("a 404 refusal is the typed error, not the cached copy");

    assert!(
        matches!(
            error,
            DetectorWeightsError::GitTransport { ref host, ref revision, .. }
                if host.as_deref() == Some("example.com") && revision == "main"
        ),
        "{error}"
    );
    assert_eq!(
        std::fs::read(&cached).expect("the stale cache file is left as it was"),
        b"cached-branch-weights",
        "the refusal serves no bytes and leaves the cache untouched"
    );
}

#[test]
fn a_branch_source_with_no_cached_copy_refuses_on_a_transient_failure() {
    let cache = tempfile::tempdir().expect("a temporary cache directory");
    let source = git_source("main");
    let git = FakeGitFetch::failing(FakeFailure::Transient(TransientCause::Connect));

    let error = fetch_detector_weights_with_git(&source, cache.path(), &git)
        .expect_err("a transient failure with no cached copy is the typed error");

    assert!(
        matches!(
            error,
            DetectorWeightsError::GitUnreachable { ref host, ref revision, .. }
                if host.as_deref() == Some("example.com") && revision == "main"
        ),
        "{error}"
    );
    assert!(
        !cache.path().join("git").exists(),
        "a failed fetch leaves nothing in the cache"
    );
}

#[test]
fn a_release_at_a_tag_with_a_cached_copy_makes_no_request() {
    let cache = tempfile::tempdir().expect("a temporary cache directory");
    let cached = release_cache_path(
        cache.path(),
        "example",
        "detector",
        "v1.2.1",
        "silero_vad_v6.onnx",
    );
    write_file(&cached, b"cached-release-weights");
    let source = DetectorWeightsSource::Release {
        owner: "example".to_string(),
        repo: "detector".to_string(),
        tag: "v1.2.1".to_string(),
        asset: "silero_vad_v6.onnx".to_string(),
    };

    let outcome = fetch_detector_weights_with_release(&source, cache.path(), &PanickingReleaseHttp)
        .expect("the release at a tag is served from the cache");

    assert_eq!(outcome.bytes, b"cached-release-weights");
    assert_eq!(outcome.origin, DetectorWeightsOrigin::Cached);
    assert_eq!(outcome.source.kind(), "release");
    assert_eq!(outcome.source.host().as_deref(), Some("github.com"));
    assert_eq!(
        outcome.source.repository().as_deref(),
        Some("example/detector")
    );
    assert_eq!(outcome.source.revision().as_deref(), Some("v1.2.1"));
}

#[test]
fn a_local_source_writes_no_cache_entry() {
    let directory = tempfile::tempdir().expect("a temporary directory");
    let weights = directory.path().join("silero_vad_v6.onnx");
    std::fs::write(&weights, b"local-weights").expect("the local fixture writes");
    let cache = directory.path().join("cache");
    let source = DetectorWeightsSource::Local(weights);
    let git = FakeGitFetch::serving(Vec::new());

    let outcome =
        fetch_detector_weights_with_git(&source, &cache, &git).expect("the local file resolves");

    assert_eq!(outcome.bytes, b"local-weights");
    assert_eq!(outcome.source.kind(), "local");
    assert!(!cache.exists(), "a local read creates no cache directory");
}

#[test]
fn a_hub_source_writes_no_file_under_the_project_cache() {
    let cache = tempfile::tempdir().expect("a temporary cache directory");
    let source = DetectorWeightsSource::Hub {
        reference: "SYSTRAN/silero-vad".to_string(),
        file: "silero_vad_v6.onnx".to_string(),
        revision: Revision::Pinned(REVISION.to_string()),
    };
    let hub = FakeHubFetch {
        bytes: b"hub-weights".to_vec(),
    };

    let outcome = fetch_detector_weights_with_hub(&source, cache.path(), &hub)
        .expect("the hub file resolves");

    assert_eq!(outcome.bytes, b"hub-weights");
    assert_eq!(outcome.origin, DetectorWeightsOrigin::Fetched);
    assert!(
        !cache.path().join("hub").exists(),
        "the hub form writes no second copy in this project's cache"
    );
}
