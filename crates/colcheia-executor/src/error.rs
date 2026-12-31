//! Executor refusals:
//! - DuplicateArchitecture refuses a second registration.
//! - ArchitectureMismatch refuses lookup with another engine type.
//! - UnknownArchitecture refuses an unregistered identifier.
//! - ArchitectureNotLoaded refuses engine access before loading.
//! - CacheNotAllocated refuses cache access before the slot's allocation.
//! - CacheAllocation carries the slot allocation's typed refusal.
//! - CacheReset carries the slot reset's typed refusal.
//! - ArchitectureLoad carries the loader's typed refusal.
//! - WarmupShapes carries the refused warm-up shape enumeration.
//! - Warmup carries the refused warm-up bucket and its shape's name.
//! - InvalidCommitRecord refuses a ref record or hub-reported commit that is
//!   not a full 40-hex sha.
//! - RefSymlink refuses a ref path that is a symlink.
//! - ModelHomeUnset refuses a resolution with no resolvable model home.
//! - DetectorWeightsError refuses a detector-weights reference that matches
//!   no source grammar and names no existing file, and a local read, hub
//!   fetch, git fetch, release fetch or cache store that failed.

use burn::cubecl::RuntimeId;
use thiserror::Error;

use crate::checkpoints::{ReleaseAssetError, WeightsCacheError};

/// Refusal to access an executor resource.
#[derive(Debug, Error)]
pub enum ExecutorError {
    /// The identifier is already registered.
    #[error("architecture `{id}` is already registered")]
    DuplicateArchitecture { id: crate::ArchitectureId },
    /// The identifier is registered to a different engine type.
    #[error("architecture `{id}` is registered with another engine type")]
    ArchitectureMismatch { id: crate::ArchitectureId },
    /// No architecture is registered under this identifier.
    #[error("unknown architecture `{id}`")]
    UnknownArchitecture { id: crate::ArchitectureId },
    /// The architecture has not loaded its engine yet.
    #[error("architecture `{id}` has not been loaded")]
    ArchitectureNotLoaded { id: crate::ArchitectureId },
    /// No cache slot has been allocated for this architecture.
    #[error("architecture `{id}` has no cache slot allocated")]
    CacheNotAllocated { id: crate::ArchitectureId },
    /// The registered architecture refused to allocate its cache slot.
    #[error("failed to allocate architecture `{id}` cache")]
    CacheAllocation {
        id: crate::ArchitectureId,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// The registered architecture refused to reset its cache slot.
    #[error("failed to reset architecture `{id}` cache")]
    CacheReset {
        id: crate::ArchitectureId,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// The registered architecture refused to load its engine.
    #[error("failed to load architecture `{id}`")]
    ArchitectureLoad {
        id: crate::ArchitectureId,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// The registered architecture refused to enumerate its warm-up shapes.
    #[error("failed to enumerate architecture `{id}` warm-up shapes")]
    WarmupShapes {
        id: crate::ArchitectureId,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// The registered architecture refused a warm-up bucket.
    #[error("failed to warm architecture `{id}` shape `{shape}`")]
    Warmup {
        id: crate::ArchitectureId,
        shape: crate::WarmupShape,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// The name is already carried by a registered checkpoint loader.
    #[error("checkpoint loader `{name}` is already registered")]
    DuplicateLoader { name: String },
    /// No checkpoint loader is registered under this name.
    #[error("unknown checkpoint loader `{name}`")]
    UnknownLoader { name: String },
    /// The checkpoint loader refused to resolve the source before any load.
    #[error("checkpoint resolution refused")]
    CheckpointResolve {
        #[source]
        source: CheckpointResolveError,
    },
}

/// What refused a checkpoint resolution, named for the failure it carries.
#[derive(Debug, Error)]
pub enum CheckpointResolveError {
    /// The local checkpoint path does not exist or is not a directory.
    #[error("local checkpoint path `{path}` does not exist or is not a directory")]
    LocalUnavailable { path: std::path::PathBuf },
    /// A file the architecture names is absent from the local checkpoint.
    #[error("local checkpoint path `{path}` lacks `{file}`")]
    LocalFileMissing {
        path: std::path::PathBuf,
        file: String,
    },
    /// The remote reference is not a plain `owner/name` pair.
    #[error("checkpoint reference `{reference}` is not an `owner/name` pair")]
    InvalidReference { reference: String },
    /// The remote reference carries path characters; refused, not sanitized.
    #[error("checkpoint reference `{reference}` carries path characters")]
    UnsafeReference { reference: String },
    /// The pinned revision carries path characters; refused, not sanitized.
    #[error("checkpoint revision `{revision}` carries path characters")]
    UnsafeRevision { revision: String },
    /// The pinned revision names neither a full commit sha nor a tag name;
    /// the pin contract names tags and shas only.
    #[error("checkpoint revision `{revision}` is neither a full commit sha nor a tag name")]
    InvalidRevision { revision: String },
    /// A declared checkpoint file name carries path characters.
    #[error("checkpoint file `{file}` carries path characters")]
    UnsafeFileName { file: String },
    /// The revision could not be resolved to a commit the hub names.
    #[error(
        "revision `{revision}` of `{reference}` could not be resolved under the model home `{}`",
        home.display()
    )]
    UnresolvedRevision {
        reference: String,
        revision: String,
        home: std::path::PathBuf,
    },
    /// The home's `refs` record or the hub's reported commit is not a full
    /// 40-hex sha; the record is refused, never silently re-fetched over a
    /// tree another writer laid.
    #[error(
        "the commit recorded for `{reference}` at revision `{revision}` under the model home `{}` is not a full 40-hex sha",
        home.display()
    )]
    InvalidCommitRecord {
        reference: String,
        revision: String,
        home: std::path::PathBuf,
    },
    /// The `refs` path is a symlink; the ref is refused, never written
    /// through it.
    #[error(
        "the home's ref `{}` is a symlink; refusing to write through it",
        path.display()
    )]
    RefSymlink { path: std::path::PathBuf },
    /// No model home resolved: no hub cache variable and no user home.
    #[error(
        "no model home: no hub cache variable and no user home; the loader never caches under a world-writable directory"
    )]
    ModelHomeUnset,
    /// The fetch refused or failed; the client's error is the source.
    #[error(
        "fetching `{reference}` at revision `{revision}` into the model home `{}` failed: {source}",
        home.display()
    )]
    FetchFailed {
        reference: String,
        revision: String,
        home: std::path::PathBuf,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// The hub client could not be constructed.
    #[error("the checkpoint loader's hub client could not be constructed")]
    ClientUnavailable {
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// An I/O operation on the model home refused.
    #[error("an I/O operation on `{}` refused", path.display())]
    HomeIo {
        path: std::path::PathBuf,
        #[source]
        source: std::io::Error,
    },
}

/// What refused a detector-weights reference.
#[derive(Debug, Error)]
pub enum DetectorWeightsError {
    /// The value matches no source grammar and names no existing file.
    #[error(
        "detector weights reference `{reference}` matches no source grammar and names no existing file"
    )]
    UnrecognizedReference {
        /// The value that matched no form.
        reference: String,
    },
    /// A `release:` reference is not `release:<owner>/<repo>#<tag>:<asset>`.
    #[error("release reference `{reference}` is not `release:<owner>/<repo>#<tag>:<asset>`")]
    InvalidReleaseReference {
        /// The value that did not parse.
        reference: String,
    },
    /// A hub reference is not `org/name:file`.
    #[error("hub reference `{reference}` is not `org/name:file`")]
    InvalidHubReference {
        /// The value that did not parse.
        reference: String,
    },
    /// The git reference's URL is not a URL. The URL is never named; the host
    /// is named when the text parses far enough to carry one.
    #[error("unparseable git reference{}", format_git_host(.host.as_deref()))]
    InvalidGitUrl {
        /// The host the URL names, when its text parses far enough to carry one.
        host: Option<String>,
    },
    /// A git reference is not `git+<url>#<revision>:<path>`. The URL is never
    /// named; the host is named when the URL parses and carries one.
    #[error(
        "git reference{} is not `git+<url>#<revision>:<path>`",
        format_git_host(.host.as_deref())
    )]
    InvalidGitReference {
        /// The host the URL names, when it parses and carries one.
        host: Option<String>,
    },
    /// A git reference names no revision and no revision variable supplies one.
    #[error("git reference{} names no revision", format_git_host(.host.as_deref()))]
    MissingGitRevision {
        /// The host the URL names, when it parses and carries one.
        host: Option<String>,
    },
    /// Reading a local detector-weights file failed.
    #[error("reading the detector weights file `{}` failed: {source}", path.display())]
    LocalRead {
        /// The local file that was read.
        path: std::path::PathBuf,
        #[source]
        source: std::io::Error,
    },
    /// Fetching a hub detector-weights file failed.
    #[error("fetching the detector weights file `{file}` of `{reference}` failed: {source}")]
    HubFetch {
        /// The hub reference the file was fetched from.
        reference: String,
        /// The file name within the hub repository.
        file: String,
        #[source]
        source: Box<CheckpointResolveError>,
    },
    /// The git repository a git reference names could not be reached: the
    /// transport did not connect, or the URL names no repository.
    #[error(
        "the detector weights git repository{} could not be reached at revision `{revision}`: {source}",
        format_git_host(.host.as_deref())
    )]
    GitUnreachable {
        /// The host the URL names, when it parses and carries one.
        host: Option<String>,
        /// The revision the source names.
        revision: String,
        /// The failure summary that kept the repository from being reached,
        /// with any URL userinfo removed.
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// The git repository a git reference names has no such revision.
    #[error(
        "the detector weights git repository{} has no revision `{revision}`",
        format_git_host(.host.as_deref())
    )]
    GitRevisionUnknown {
        /// The host the URL names, when it parses and carries one.
        host: Option<String>,
        /// The revision the source names.
        revision: String,
    },
    /// The fetched commit's tree has no file blob at the path a git
    /// reference names.
    #[error(
        "the detector weights git repository{} has no file `{path}` at revision `{revision}`",
        format_git_host(.host.as_deref())
    )]
    GitPathAbsent {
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
        "fetching the detector weights from the git repository{} at revision `{revision}` failed: {source}",
        format_git_host(.host.as_deref())
    )]
    GitTransport {
        /// The host the URL names, when it parses and carries one.
        host: Option<String>,
        /// The revision the source names.
        revision: String,
        /// The failure summary that failed the fetch, with any URL userinfo
        /// removed.
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// A release fetch that failed, with the release module's typed error.
    #[error(transparent)]
    ReleaseAsset(#[from] ReleaseAssetError),
    /// Storing a cached copy failed, with the cache module's typed error.
    #[error(transparent)]
    WeightsCache(#[from] WeightsCacheError),
}

pub(crate) fn format_git_host(host: Option<&str>) -> String {
    match host {
        Some(host) => format!(" for host `{host}`"),
        None => String::new(),
    }
}

/// A failure summary carried as an error chain's source: the failure's
/// display text and its source chain's, with any URL userinfo removed.
#[derive(Debug)]
pub(crate) struct RedactedSummary(String);

impl RedactedSummary {
    /// Summarize `error`'s display text and its source chain's, each with any
    /// URL userinfo removed, joined with `: `.
    pub(crate) fn new(error: &(impl std::error::Error + ?Sized)) -> Self {
        Self(redact_chain(error))
    }
}

impl std::fmt::Display for RedactedSummary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RedactedSummary {}

/// The text with every URL's `scheme://user:pass@` userinfo removed. The
/// host stays; the credentials never do.
fn redact_userinfo(text: &str) -> String {
    let mut redacted = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(offset) = rest.find("://") {
        let authority_start = offset + 3;
        redacted.push_str(&rest[..authority_start]);
        rest = &rest[authority_start..];
        let authority_end = rest
            .find(|character: char| {
                matches!(character, '/' | '?' | '#' | '"' | '\'' | '<' | '>')
                    || character.is_whitespace()
            })
            .unwrap_or(rest.len());
        let authority = &rest[..authority_end];
        match authority.rsplit_once('@') {
            Some((_, host)) => redacted.push_str(host),
            None => redacted.push_str(authority),
        }
        rest = &rest[authority_end..];
    }
    redacted.push_str(rest);
    redacted
}

/// The display text of `error` and of every error in its source chain, each
/// with any URL userinfo removed, joined with `: `.
fn redact_chain(error: &(impl std::error::Error + ?Sized)) -> String {
    let mut text = redact_userinfo(&error.to_string());
    let mut source = error.source();
    while let Some(level) = source {
        text.push_str(": ");
        text.push_str(&redact_userinfo(&level.to_string()));
        source = level.source();
    }
    text
}

/// What one probed runtime answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeProbe {
    /// The build does not compile this runtime in.
    NotLinked {
        /// The runtime that was probed.
        runtime: RuntimeId,
    },
    /// The runtime is compiled in and this machine has no device of it.
    NoDevice {
        /// The runtime that was probed.
        runtime: RuntimeId,
        /// How many devices of that kind the runtime reports it has.
        available: usize,
    },
}

/// Why no accelerator device was found at startup.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[error("{}", format_probed(.probed))]
pub struct DeviceAbsence {
    pub(super) probed: Vec<RuntimeProbe>,
}

fn format_probed(probed: &[RuntimeProbe]) -> String {
    if probed.is_empty() {
        return "no accelerator device present: no accelerator runtime is compiled in".into();
    }
    let descriptions: Vec<String> = probed
        .iter()
        .map(|probe| match probe {
            RuntimeProbe::NotLinked { runtime } => {
                format!("the {runtime:?} runtime is not linked in this build")
            }
            RuntimeProbe::NoDevice { runtime, available } => {
                format!("the {runtime:?} runtime has no device ({available} present)")
            }
        })
        .collect();
    format!("no accelerator device present: {}", descriptions.join("; "))
}

impl DeviceAbsence {
    /// What each probed runtime answered, in probe order.
    pub fn probed(&self) -> &[RuntimeProbe] {
        &self.probed
    }
}

/// What opening or appending to the logit-margin capture record refused.
#[derive(Debug, Error)]
pub enum CaptureError {
    /// The record names no file, so there is nothing to append to.
    #[error("the logit-margin capture names no file")]
    MissingPath,
    /// The record's file could not be opened for appending.
    #[error(
        "the logit-margin capture `{}` could not be opened for appending: {source}",
        path.display()
    )]
    Unreadable {
        /// The file the record was asked to append to.
        path: std::path::PathBuf,
        /// Why the open refused.
        #[source]
        source: std::io::Error,
    },
    /// One record line could not be written.
    #[error("the logit-margin capture line could not be written: {source}")]
    Write {
        /// Why the write refused.
        #[source]
        source: std::io::Error,
    },
}

/// Why a decode request is refused before any step runs.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum RequestError {
    /// The forced decoder prefix carries no tokens.
    #[error("the forced decoder prefix must not be empty")]
    EmptyPrefix,
    /// A forced-prefix token addresses no row of the logits table.
    #[error(
        "the forced decoder prefix token {token} at position {position} is outside the vocabulary of {vocab_size} tokens"
    )]
    PrefixTokenOutOfVocabulary {
        /// Where the token sits in the prefix.
        position: usize,
        /// The out-of-vocabulary token.
        token: u32,
        /// The logits table's row count.
        vocab_size: usize,
    },
    /// The length bound sits outside what the positional table can address.
    #[error(
        "the maximum decoder length {max_length} must sit between the prefix length {prefix_length} and the positional table's {max_target_positions}"
    )]
    LengthOutOfTable {
        /// The requested length bound.
        max_length: usize,
        /// How many tokens the prefix already fixes.
        prefix_length: usize,
        /// The positional table's row count.
        max_target_positions: u32,
    },
}

/// What a decode through [`crate::decode::DecodeWithSlot`] or the module's
/// free decode functions can refuse. `E` is the caller's scorer or transcript
/// error type; it rides whole as the source of the failure it caused.
#[derive(Debug, Error)]
pub enum DecodeError<E> {
    /// The model's configuration record cannot resolve the timestamped
    /// prefix or the timestamp range.
    #[error("the checkpoint record cannot resolve the decode's prefix")]
    Config {
        /// The model crate's configuration error.
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// The request is refused: an empty or out-of-vocabulary prefix, or a
    /// length bound outside the positional table.
    #[error("the decode request is refused: {0}")]
    Request(#[from] RequestError),
    /// The scorer refused the step's continuation of `token` at `position`.
    #[error("the scorer refused the step's logits at position {position} (token {token})")]
    Scorer {
        /// The step whose logits the scorer refused.
        position: usize,
        /// The token the step continued from.
        token: u32,
        /// The scorer's own error.
        #[source]
        source: E,
    },
    /// The transcript decoder refused the segment's tokens at `position`.
    #[error("the transcript decoder refused the segment's tokens at position {position}")]
    Transcript {
        /// The segment whose tokens the transcript decoder refused.
        position: usize,
        /// The transcript decoder's own error.
        #[source]
        source: E,
    },
    /// The logit-margin capture could not be opened or appended.
    #[error("the logit-margin capture failed: {0}")]
    Capture(#[from] CaptureError),
    /// The read-back logits hold fewer entries than the timestamp range's
    /// start index.
    #[error(
        "the read-back logits hold {len} entries, but the timestamp range starts at {timestamp_begin}"
    )]
    LogitsBelowTimestampBegin {
        /// How many entries the read-back logits hold.
        len: usize,
        /// The timestamp range's first index.
        timestamp_begin: u32,
    },
    /// The read-back logits hold more entries than a token id can address.
    #[error("the read-back logits hold {len} entries, beyond a token id's range")]
    LogitsExceedTokenId {
        /// How many entries the read-back logits hold.
        len: usize,
    },
    /// Every logit is suppressed or non-finite, so no token can be picked.
    #[error("every decoder token is suppressed or has an invalid logit")]
    NoUnsuppressedCandidate {
        /// The step whose logits held no pickable token.
        position: usize,
    },
    /// A timestamped token lies below the timestamp range's start.
    #[error(
        "the timestamp token {token} at position {position} is below the range that starts at {timestamp_begin}"
    )]
    TimestampTokenBelowRange {
        /// The step or segment position holding the token.
        position: usize,
        /// The timestamped token.
        token: u32,
        /// The timestamp range's first index.
        timestamp_begin: u32,
    },
    /// The timestamped position is not a finite number of seconds.
    #[error("the timestamped position {position} is not finite")]
    TimestampPositionNotFinite {
        /// The step position that did not resolve.
        position: usize,
    },
    /// The requested beam-candidate count exceeds the vocabulary.
    #[error("the beam candidate count {keep} exceeds the vocabulary of {vocab_size} tokens")]
    BeamCandidateCountOutOfVocabulary {
        /// How many candidates each beam was asked to keep.
        keep: usize,
        /// The logits table's row count.
        vocab_size: usize,
    },
    /// The beam search refused a step.
    #[error("the beam search refused a step: {source}")]
    BeamSearchStep {
        /// Why the search refused the step.
        #[source]
        source: colcheia_beam_search::StepError,
    },
    /// The KV cache could not be reordered to the surviving beams.
    #[error("the KV cache could not be reordered to the surviving beams: {source}")]
    BeamCacheReorder {
        /// Why the reorder refused.
        #[source]
        source: colcheia_layers::cache::CacheError,
    },
    /// The beam-step read-back transaction failed.
    #[error("the beam candidates read-back failed: {source}")]
    BeamReadbackTransaction {
        /// Why the transaction refused.
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// The read-back transaction returned fewer entries than the tensors
    /// registered into it.
    #[error("the beam candidates read-back returned fewer entries than were registered")]
    BeamReadbackMissing,
    /// The beam candidate scores could not be decoded from the read-back.
    #[error("the beam candidate scores could not be decoded: {source}")]
    BeamScoresUnreadable {
        /// Why the scores refused to decode.
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// The beam candidate indices could not be decoded from the read-back.
    #[error("the beam candidate indices could not be decoded: {source}")]
    BeamIndicesUnreadable {
        /// Why the indices refused to decode.
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// The read-back entries do not hold one score and one index per beam
    /// and kept candidate.
    #[error(
        "the beam candidate read-back holds {entries} entries, but {expected} were registered"
    )]
    BeamReadbackShape {
        /// How many entries the read-back held.
        entries: usize,
        /// How many entries the beam shape requires.
        expected: usize,
    },
    /// A read-back candidate index does not fit a token id.
    #[error("the beam candidate token {token} does not fit a token id")]
    BeamTokenIdOutOfRange {
        /// The index the read-back carried.
        token: i64,
    },
}

#[cfg(test)]
mod tests {
    use super::redact_userinfo;

    #[test]
    fn redact_userinfo_strips_a_urls_userinfo() {
        assert_eq!(
            redact_userinfo("https://user:secret@example.com/owner/repo"),
            "https://example.com/owner/repo"
        );
        assert_eq!(
            redact_userinfo(
                "Credentials provided for \"https://user:secret@example.com/owner/repo\" were not accepted"
            ),
            "Credentials provided for \"https://example.com/owner/repo\" were not accepted"
        );
    }

    #[test]
    fn redact_userinfo_leaves_a_url_without_userinfo_alone() {
        assert_eq!(
            redact_userinfo("https://example.com/owner/repo"),
            "https://example.com/owner/repo"
        );
        assert_eq!(
            redact_userinfo("ssh://example.com:2222/owner/repo"),
            "ssh://example.com:2222/owner/repo"
        );
    }

    #[test]
    fn redact_userinfo_leaves_a_message_without_a_url_alone() {
        assert_eq!(
            redact_userinfo("the connection was refused"),
            "the connection was refused"
        );
    }

    /// A synthetic error whose display text carries a URL and whose source
    /// chain is as deep as it is built.
    #[derive(Debug)]
    struct Chained {
        text: &'static str,
        source: Option<Box<Chained>>,
    }

    impl std::fmt::Display for Chained {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(self.text)
        }
    }

    impl std::error::Error for Chained {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            self.source
                .as_deref()
                .map(|source| source as &(dyn std::error::Error + 'static))
        }
    }

    #[test]
    fn redacted_summary_carries_the_whole_source_chain() {
        let bottom = Chained {
            text: "no CA certificates https://user:pass@host/",
            source: None,
        };
        let middle = Chained {
            text: "client https://user:pass@host/",
            source: Some(Box::new(bottom)),
        };
        let top = Chained {
            text: "transport https://user:pass@host/",
            source: Some(Box::new(middle)),
        };

        assert_eq!(
            super::RedactedSummary::new(&top).to_string(),
            "transport https://host/: client https://host/: no CA certificates https://host/"
        );
    }
}
