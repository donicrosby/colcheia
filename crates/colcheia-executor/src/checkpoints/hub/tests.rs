//! The hub-backed loader's tests against a loopback hub the tests start
//! themselves. No test touches the network beyond it, and no test asserts
//! the client's internals — the loopback server answers the client's own
//! requests, and the suite proves this repository's behavior: which files
//! are fetched, how many requests a settle pays, and what is refused.

use std::net::{IpAddr, Ipv4Addr};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use super::{HubCheckpointLoader, HUB_LOADER_NAME};
use crate::checkpoint::{CheckpointSource, Revision};
use crate::checkpoints::loader::CheckpointLoader;
use crate::error::CheckpointResolveError;

/// The commit sha every fake revision settles to: 40 hex characters.
const COMMIT: &str = "a94a8fe5ccb19ba61c4c0873d391e987982fbbd3";
const REFERENCE: &str = "testorg/testmodel";
const FILES: &[(&str, &[u8])] = &[
    ("config.json", br#"{"model": "test"}"#),
    (
        "model.safetensors",
        b"fake-weights-that-only-need-to-round-trip",
    ),
];

/// One request the loopback hub saw, as `METHOD path`.
#[derive(Debug)]
struct SeenRequest {
    method: String,
    path: String,
}

/// A loopback hub answering the client at its tag: the revision-resolution
/// API, and per-file `HEAD`/`GET` on the resolve path with the `ETag` and
/// `X-Repo-Commit` headers the client's download reads. Only the paths the
/// tests exercise exist; anything else is a 404 the client surfaces.
struct LoopbackHub {
    server: Arc<tiny_http::Server>,
    address: std::net::SocketAddr,
    requests: Arc<Mutex<Vec<SeenRequest>>>,
    thread: Option<JoinHandle<()>>,
}

impl LoopbackHub {
    fn start(files: &'static [(&'static str, &'static [u8])]) -> Self {
        Self::with_failure(files, None)
    }

    /// A loopback hub that answers every request with `status` — the
    /// transient-failure class the loader falls back from (503) and the
    /// refusal class it does not (404).
    fn failing(files: &'static [(&'static str, &'static [u8])], status: u16) -> Self {
        Self::with_failure(files, Some(status))
    }

    fn with_failure(
        files: &'static [(&'static str, &'static [u8])],
        fail_status: Option<u16>,
    ) -> Self {
        let server = Arc::new(
            tiny_http::Server::http((IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
                .expect("the loopback hub binds"),
        );
        let address = match server.server_addr() {
            tiny_http::ListenAddr::IP(address) => address,
            _ => panic!("the loopback hub binds an IP address"),
        };
        let requests = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&requests);
        // The accept loop runs until `drop` unblocks the server.
        let thread = {
            let server = Arc::clone(&server);
            std::thread::spawn(move || {
                for request in server.incoming_requests() {
                    handle(request, files, &seen, fail_status);
                }
            })
        };
        Self {
            server,
            address,
            requests,
            thread: Some(thread),
        }
    }

    fn endpoint(&self) -> String {
        format!("http://{}", self.address)
    }

    fn seen(&self) -> Vec<String> {
        self.requests
            .lock()
            .expect("the request log is not poisoned")
            .iter()
            .map(|request| format!("{} {}", request.method, request.path))
            .collect()
    }
}

impl Drop for LoopbackHub {
    fn drop(&mut self) {
        // Wake the accept loop and reap the thread.
        self.server.unblock();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn handle(
    request: tiny_http::Request,
    files: &'static [(&'static str, &'static [u8])],
    seen: &Arc<Mutex<Vec<SeenRequest>>>,
    fail_status: Option<u16>,
) {
    let method = request.method().to_string();
    let path = request.url().to_string();
    seen.lock()
        .expect("the request log is not poisoned")
        .push(SeenRequest {
            method: method.clone(),
            path: path.clone(),
        });

    if let Some(status) = fail_status {
        let _ =
            request.respond(tiny_http::Response::from_data(Vec::new()).with_status_code(status));
        return;
    }

    let respond = |response: tiny_http::Response<std::io::Cursor<Vec<u8>>>| {
        let _ = request.respond(response);
    };
    let body = |bytes: &[u8]| {
        tiny_http::Response::from_data(bytes.to_vec())
            .with_header(
                tiny_http::Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..])
                    .expect("a static header"),
            )
            .with_header(
                tiny_http::Header::from_bytes(
                    &b"Content-Length"[..],
                    bytes.len().to_string().as_bytes(),
                )
                .expect("a static header"),
            )
    };

    // Revision resolution: `/api/models/<org>/<name>[/revision/<rev>]`.
    if method == "GET" && path.starts_with("/api/models/testorg/testmodel") {
        if path == "/api/models/testorg/testmodel"
            || path == "/api/models/testorg/testmodel/revision/main"
            || path == "/api/models/testorg/testmodel/revision/v1.0.0"
            || path == "/api/models/testorg/testmodel/revision/refs%2Ftags%2Fv1.0.0"
        {
            let payload = format!(r#"{{"id": "testorg/testmodel", "sha": "{COMMIT}"}}"#);
            respond(body(payload.as_bytes()));
        } else {
            respond(tiny_http::Response::from_data(Vec::new()).with_status_code(404));
        }
        return;
    }

    // Per-file resolve path: `HEAD`/`GET /<org>/<name>/resolve/<sha>/<file>`.
    let prefix = format!("/testorg/testmodel/resolve/{COMMIT}/");
    if let Some(file) = path.strip_prefix(&prefix) {
        let found = files
            .iter()
            .find(|(name, _)| *name == file)
            .map(|(_, bytes)| *bytes);
        match (method.as_str(), found) {
            ("HEAD", Some(bytes)) => {
                let response = tiny_http::Response::from_data(Vec::new())
                    .with_header(header("ETag", "\"fake-etag-1234\""))
                    .with_header(header("X-Repo-Commit", COMMIT))
                    .with_header(header("Content-Length", &bytes.len().to_string()));
                respond(response);
            }
            ("GET", Some(bytes)) => respond(body(bytes)),
            (_, _) => respond(tiny_http::Response::from_data(Vec::new()).with_status_code(404)),
        }
        return;
    }

    respond(tiny_http::Response::from_data(Vec::new()).with_status_code(404));
}

fn header(name: &str, value: &str) -> tiny_http::Header {
    tiny_http::Header::from_bytes(name.as_bytes(), value.as_bytes()).expect("a static header")
}

/// A fresh model home under the test temporary directory.
fn temp_home(test: &str) -> PathBuf {
    let unique = std::process::id();
    let path = std::env::temp_dir().join(format!("colcheia-executor-{test}-{}", unique));
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).expect("the test home is created");
    path
}

/// Lay the home tree the hub's tooling lays: a content blob per file and a
/// snapshot pointer per file, keyed by the commit sha.
fn lay_hub_tree(home: &Path, files: &[(&str, &[u8])]) {
    let folder = home.join("models--testorg--testmodel");
    for (index, (name, bytes)) in files.iter().enumerate() {
        let blob = folder.join("blobs").join(format!("etag-{index}"));
        if let Some(parent) = blob.parent() {
            std::fs::create_dir_all(parent).expect("the blob directory is created");
        }
        std::fs::write(&blob, bytes).expect("the blob is laid");
        let pointer = folder.join("snapshots").join(COMMIT).join(name);
        if let Some(parent) = pointer.parent() {
            std::fs::create_dir_all(parent).expect("the snapshot directory is created");
        }
        link_blob(&blob, &pointer);
    }
}

#[cfg(unix)]
fn link_blob(blob: &Path, pointer: &Path) {
    std::os::unix::fs::symlink(blob, pointer).expect("the snapshot pointer is laid");
}

#[cfg(windows)]
fn link_blob(blob: &Path, pointer: &Path) {
    std::fs::hard_link(blob, pointer).expect("the snapshot pointer is laid");
}

fn remote(revision: Revision) -> CheckpointSource {
    CheckpointSource::Remote {
        reference: REFERENCE.to_string(),
        revision,
    }
}

fn loader(endpoint: &str, home: &Path) -> HubCheckpointLoader {
    HubCheckpointLoader::with_settings(endpoint, home.to_path_buf())
}

#[test]
fn local_path_lacking_a_named_file_is_refused_before_any_request() {
    // The endpoint names a port nothing listens on: any request would be
    // refused, so settling to the typed file refusal proves none was made.
    let home = temp_home("local-missing");
    let checkpoint = home.join("local-checkpoint");
    std::fs::create_dir_all(&checkpoint).expect("the local checkpoint exists");
    let loader = loader("http://127.0.0.1:1", &home);

    let error = loader
        .settle(
            &CheckpointSource::Local {
                path: checkpoint.clone(),
            },
            &["model.safetensors"],
        )
        .expect_err("the absent named file is refused");

    assert!(
        matches!(
            error,
            CheckpointResolveError::LocalFileMissing { ref file, .. } if file == "model.safetensors"
        ),
        "the refusal names the file: {error}"
    );

    let error = loader
        .settle(
            &CheckpointSource::Local {
                path: home.join("absent"),
            },
            &[],
        )
        .expect_err("the missing path is refused");
    assert!(
        matches!(error, CheckpointResolveError::LocalUnavailable { .. }),
        "the refusal names the path: {error}"
    );
}

#[test]
fn remote_fetches_only_the_absent_files() {
    let hub = LoopbackHub::start(FILES);
    let home = temp_home("fetch-absent");
    lay_hub_tree(&home, &FILES[..1]); // config.json present; model.safetensors absent
    let loader = loader(&hub.endpoint(), &home);

    let directory = match loader.settle(
        &remote(Revision::Pinned(COMMIT.to_string())),
        &["config.json", "model.safetensors"],
    ) {
        Ok(directory) => directory,
        Err(error) => panic!(
            "the settle fetches the absent file: {error}; seen: {:?}",
            hub.seen()
        ),
    };

    assert_eq!(
        directory,
        home.join("models--testorg--testmodel/snapshots")
            .join(COMMIT)
    );
    assert_eq!(
        std::fs::read(directory.join("model.safetensors")).expect("the fetched file is read"),
        FILES[1].1
    );
    let seen = hub.seen();
    assert_eq!(
        seen,
        vec![
            format!("HEAD /testorg/testmodel/resolve/{COMMIT}/model.safetensors"),
            format!("GET /testorg/testmodel/resolve/{COMMIT}/model.safetensors"),
        ],
        "only the absent file is requested, once: {seen:?}"
    );
}

#[test]
fn a_laid_home_tree_is_served_without_a_request() {
    let hub = LoopbackHub::start(FILES);
    let home = temp_home("laid-tree");
    lay_hub_tree(&home, FILES);
    let loader = loader(&hub.endpoint(), &home);

    let directory = loader
        .settle(
            &remote(Revision::Pinned(COMMIT.to_string())),
            &["config.json", "model.safetensors"],
        )
        .expect("the laid tree settles without a fetch");

    assert!(directory.join("config.json").is_file());
    assert!(
        hub.seen().is_empty(),
        "a home the hub's tooling laid is served with zero requests"
    );
}

#[test]
fn an_explicit_tag_ref_and_a_full_sha_settle_to_the_same_tree_the_hub_tooling_lays() {
    let hub = LoopbackHub::start(FILES);
    let home = temp_home("tag-and-sha");
    lay_hub_tree(&home, FILES);
    // The hub's tooling records the tag's commit beside the snapshots.
    let refs = home.join("models--testorg--testmodel/refs/refs/tags");
    std::fs::create_dir_all(&refs).expect("the refs directory is laid");
    std::fs::write(refs.join("v1.0.0"), COMMIT).expect("the tag record is laid");
    let loader = loader(&hub.endpoint(), &home);

    let by_tag = loader
        .settle(
            &remote(Revision::Pinned("refs/tags/v1.0.0".to_string())),
            &["config.json"],
        )
        .expect("the recorded tag settles");
    let by_sha = loader
        .settle(
            &remote(Revision::Pinned(COMMIT.to_string())),
            &["config.json"],
        )
        .expect("the full sha settles");

    assert_eq!(by_tag, by_sha);
    assert!(
        hub.seen().is_empty(),
        "an explicit tag ref the home records settles without a request"
    );
}

#[test]
fn an_unknown_tag_is_a_typed_refusal_naming_source_revision_and_home() {
    let hub = LoopbackHub::start(FILES);
    let home = temp_home("unknown-tag");
    let loader = loader(&hub.endpoint(), &home);

    let error = loader
        .settle(
            &remote(Revision::Pinned("nope".to_string())),
            &["config.json"],
        )
        .expect_err("the unknown tag is refused");

    match error {
        CheckpointResolveError::UnresolvedRevision {
            reference,
            revision,
            home: refused_home,
        } => {
            assert_eq!(reference, REFERENCE);
            assert_eq!(revision, "nope");
            assert_eq!(refused_home, home);
        }
        other => panic!("expected the typed refusal, got {other}"),
    }
}

#[test]
fn latest_resolves_the_head_revision_with_one_request() {
    let hub = LoopbackHub::start(FILES);
    let home = temp_home("latest");
    let loader = loader(&hub.endpoint(), &home);

    let directory = loader
        .settle(&remote(Revision::Latest), &[])
        .expect("the head revision settles");

    assert_eq!(
        directory,
        home.join("models--testorg--testmodel/snapshots")
            .join(COMMIT)
    );
    assert_eq!(
        hub.seen(),
        vec!["GET /api/models/testorg/testmodel"],
        "an unpinned source pays the one head request and no fetch"
    );
}

#[test]
fn the_loader_registers_under_the_hub_name() {
    let home = temp_home("name");
    let loader = loader("http://127.0.0.1:1", &home);
    assert_eq!(CheckpointLoader::name(&loader), HUB_LOADER_NAME);
}

#[test]
fn a_ref_record_carrying_path_characters_is_refused_before_any_request() {
    let hub = LoopbackHub::start(FILES);
    let home = temp_home("ref-path-chars");
    let refs = home.join("models--testorg--testmodel/refs/refs/tags");
    std::fs::create_dir_all(&refs).expect("the refs directory is laid");
    std::fs::write(refs.join("v1.0.0"), "../../elsewhere").expect("the corrupt record is laid");
    let loader = loader(&hub.endpoint(), &home);

    let error = loader
        .settle(
            &remote(Revision::Pinned("refs/tags/v1.0.0".to_string())),
            &["config.json"],
        )
        .expect_err("the corrupt record is refused");

    assert!(
        matches!(
            error,
            CheckpointResolveError::InvalidCommitRecord { ref revision, .. }
                if revision == "refs/tags/v1.0.0"
        ),
        "the refusal names the ref: {error}"
    );
    assert!(
        hub.seen().is_empty(),
        "the refusal precedes any request: {:?}",
        hub.seen()
    );
}

#[test]
fn a_ref_record_with_trailing_garbage_is_refused_before_any_request() {
    let hub = LoopbackHub::start(FILES);
    let home = temp_home("ref-trailing-garbage");
    let refs = home.join("models--testorg--testmodel/refs/refs/tags");
    std::fs::create_dir_all(&refs).expect("the refs directory is laid");
    let garbage = format!("{COMMIT} trailing-garbage");
    std::fs::write(refs.join("v1.0.0"), &garbage).expect("the corrupt record is laid");
    let loader = loader(&hub.endpoint(), &home);

    let error = loader
        .settle(
            &remote(Revision::Pinned("refs/tags/v1.0.0".to_string())),
            &["config.json"],
        )
        .expect_err("the corrupt record is refused");

    assert!(
        matches!(error, CheckpointResolveError::InvalidCommitRecord { .. }),
        "the refusal names the ref: {error}"
    );
    assert!(
        hub.seen().is_empty(),
        "the refusal precedes any request: {:?}",
        hub.seen()
    );
}

#[test]
fn an_interrupted_ref_write_leaves_the_ref_absent_so_the_next_resolve_re_resolves() {
    let hub = LoopbackHub::start(FILES);
    let home = temp_home("interrupted-ref-write");
    let refs = home.join("models--testorg--testmodel/refs");
    std::fs::create_dir_all(&refs).expect("the refs directory is laid");
    // The temp file an interrupted write leaves behind, carrying garbage.
    std::fs::write(refs.join("v1.0.0.tmp"), "partial-garbage").expect("the leftover temp is laid");
    let loader = loader(&hub.endpoint(), &home);

    let directory = loader
        .settle(&remote(Revision::Pinned("v1.0.0".to_string())), &[])
        .expect("the next resolve re-resolves over the leftover temp");

    assert_eq!(
        directory,
        home.join("models--testorg--testmodel/snapshots")
            .join(COMMIT)
    );
    assert_eq!(
        std::fs::read_to_string(refs.join("v1.0.0"))
            .expect("the ref is written atomically on the re-resolve")
            .trim(),
        COMMIT
    );
    assert_eq!(
        hub.seen(),
        vec!["GET /api/models/testorg/testmodel/revision/v1.0.0"],
        "one resolution request, no fetch: {:?}",
        hub.seen()
    );
}

#[cfg(unix)]
#[test]
fn a_symlink_at_the_ref_path_is_refused_and_nothing_is_written_through_it() {
    let hub = LoopbackHub::start(FILES);
    let home = temp_home("ref-symlink");
    let refs = home.join("models--testorg--testmodel/refs");
    std::fs::create_dir_all(&refs).expect("the refs directory is laid");
    let target = home.join("no-such-target");
    std::os::unix::fs::symlink(&target, refs.join("v1.0.0"))
        .expect("the dangling ref symlink is laid");
    let loader = loader(&hub.endpoint(), &home);

    let error = loader
        .settle(&remote(Revision::Pinned("v1.0.0".to_string())), &[])
        .expect_err("the symlinked ref is refused");

    assert!(
        matches!(error, CheckpointResolveError::RefSymlink { .. }),
        "the refusal names the ref path: {error}"
    );
    assert!(
        !target.exists(),
        "nothing was written through the symlink: the target is still absent"
    );
    assert!(
        std::fs::symlink_metadata(refs.join("v1.0.0"))
            .map(|metadata| metadata.file_type().is_symlink())
            .unwrap_or(false),
        "the ref path is still the symlink"
    );
    assert_eq!(
        hub.seen(),
        vec!["GET /api/models/testorg/testmodel/revision/v1.0.0"],
        "the resolve runs, the write refuses: {:?}",
        hub.seen()
    );
}

#[test]
fn an_explicit_tag_ref_resolves_once_and_then_starts_from_the_hub_cache() {
    let hub = LoopbackHub::start(FILES);
    let home = temp_home("explicit-tag-second-start");
    let loader = loader(&hub.endpoint(), &home);
    let tag = Revision::Pinned("refs/tags/v1.0.0".to_string());

    let first = loader
        .settle(&remote(tag.clone()), &["config.json"])
        .expect("the first start resolves and fetches the tag ref");
    let after_first = hub.seen();
    assert!(
        after_first.contains(
            &"GET /api/models/testorg/testmodel/revision/refs%2Ftags%2Fv1.0.0".to_string()
        ),
        "the first start resolves the tag ref on the network: {after_first:?}"
    );
    assert_eq!(
        std::fs::read_to_string(home.join("models--testorg--testmodel/refs/refs/tags/v1.0.0"))
            .expect("the resolved commit is recorded at the tag ref")
            .trim(),
        COMMIT
    );

    let second = loader
        .settle(&remote(tag), &["config.json"])
        .expect("the second start settles from the hub cache");

    assert_eq!(second, first);
    assert_eq!(
        hub.seen().len(),
        after_first.len(),
        "the second start makes no request: {:?}",
        hub.seen()
    );
}

#[test]
fn a_short_tag_name_is_checked_on_the_network_at_each_start() {
    let hub = LoopbackHub::start(FILES);
    let home = temp_home("short-tag-network-first");
    lay_hub_tree(&home, FILES);
    let refs = home.join("models--testorg--testmodel/refs");
    std::fs::create_dir_all(&refs).expect("the refs directory is laid");
    std::fs::write(refs.join("v1.0.0"), COMMIT).expect("the tag record is laid");
    let loader = loader(&hub.endpoint(), &home);

    let directory = loader
        .settle(
            &remote(Revision::Pinned("v1.0.0".to_string())),
            &["config.json"],
        )
        .expect("the short tag resolves on the network");

    assert_eq!(
        directory,
        home.join("models--testorg--testmodel/snapshots")
            .join(COMMIT)
    );
    assert_eq!(
        hub.seen(),
        vec!["GET /api/models/testorg/testmodel/revision/v1.0.0"],
        "a short tag name is moving: the start checks the hub: {:?}",
        hub.seen()
    );
}

#[test]
fn a_branch_serves_the_recorded_copy_when_the_hub_answers_a_transient_failure() {
    let hub = LoopbackHub::failing(FILES, 503);
    let home = temp_home("branch-transient-fallback");
    lay_hub_tree(&home, FILES);
    let refs = home.join("models--testorg--testmodel/refs");
    std::fs::create_dir_all(&refs).expect("the refs directory is laid");
    std::fs::write(refs.join("main"), COMMIT).expect("the branch record is laid");
    let loader = loader(&hub.endpoint(), &home);

    let directory = loader
        .settle(
            &remote(Revision::Pinned("main".to_string())),
            &["config.json"],
        )
        .expect("the recorded copy is served on a transient failure");

    assert_eq!(
        directory,
        home.join("models--testorg--testmodel/snapshots")
            .join(COMMIT)
    );
    let seen = hub.seen();
    assert!(
        !seen.is_empty()
            && seen
                .iter()
                .all(|request| request == "GET /api/models/testorg/testmodel/revision/main"),
        "the branch is attempted on the network first: {seen:?}"
    );
}

#[test]
fn a_moving_revision_without_a_recorded_copy_refuses_on_a_transient_failure() {
    let hub = LoopbackHub::failing(FILES, 503);
    let home = temp_home("branch-transient-no-copy");
    let loader = loader(&hub.endpoint(), &home);

    let error = loader
        .settle(
            &remote(Revision::Pinned("main".to_string())),
            &["config.json"],
        )
        .expect_err("a transient failure with no recorded copy is the typed error");

    assert!(
        matches!(error, CheckpointResolveError::FetchFailed { .. }),
        "{error}"
    );
    let seen = hub.seen();
    assert!(
        !seen.is_empty()
            && seen
                .iter()
                .all(|request| request == "GET /api/models/testorg/testmodel/revision/main"),
        "the branch was attempted on the network: {seen:?}"
    );
}

#[test]
fn a_hub_refusal_does_not_fall_back_to_the_recorded_copy() {
    let hub = LoopbackHub::failing(FILES, 404);
    let home = temp_home("branch-refusal-no-fallback");
    lay_hub_tree(&home, FILES);
    let refs = home.join("models--testorg--testmodel/refs");
    std::fs::create_dir_all(&refs).expect("the refs directory is laid");
    std::fs::write(refs.join("main"), COMMIT).expect("the branch record is laid");
    let loader = loader(&hub.endpoint(), &home);

    let error = loader
        .settle(
            &remote(Revision::Pinned("main".to_string())),
            &["config.json"],
        )
        .expect_err("a refusal is the typed error, not the recorded copy");

    assert!(
        matches!(error, CheckpointResolveError::UnresolvedRevision { .. }),
        "{error}"
    );
}

#[test]
fn the_head_serves_the_recorded_main_copy_when_the_hub_answers_a_transient_failure() {
    let hub = LoopbackHub::failing(FILES, 503);
    let home = temp_home("latest-transient-fallback");
    lay_hub_tree(&home, FILES);
    let refs = home.join("models--testorg--testmodel/refs");
    std::fs::create_dir_all(&refs).expect("the refs directory is laid");
    std::fs::write(refs.join("main"), COMMIT).expect("the branch record is laid");
    let loader = loader(&hub.endpoint(), &home);

    let directory = loader
        .settle(&remote(Revision::Latest), &["config.json"])
        .expect("the recorded copy is served on a transient failure");

    assert_eq!(
        directory,
        home.join("models--testorg--testmodel/snapshots")
            .join(COMMIT)
    );
    let seen = hub.seen();
    assert!(
        !seen.is_empty()
            && seen
                .iter()
                .all(|request| request == "GET /api/models/testorg/testmodel"),
        "the head is attempted on the network first: {seen:?}"
    );
}
