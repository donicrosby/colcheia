//! The hub-backed checkpoint loader: the first registered loader, serving
//! remote sources by default. It drives the hub client at its tag — never a
//! hand-rolled downloader — and settles into the home the client's own
//! tooling lays, so a laid home is served without a request.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use hf_hub::{HFClient, HFClientSync, HFError};

use crate::checkpoint::{CheckpointSource, Revision};
use crate::checkpoints::home::{
    is_full_sha, model_home, parse_reference, read_ref, repository_folder, snapshot_dir,
    validate_file_name, validate_revision_pin, validated_commit, write_ref,
};
use crate::checkpoints::loader::{settle_local, CheckpointLoader};
use crate::error::CheckpointResolveError;

/// The open name the hub-backed loader registers under.
pub const HUB_LOADER_NAME: &str = "hub";

/// The hub's production endpoint, fixed at the dependency's tag. The builder
/// setting wins over the `HF_ENDPOINT` variable, so pointing the loader
/// elsewhere is this constructor's argument, never an inherited environment.
const HUB_ENDPOINT: &str = "https://huggingface.co";

/// The hub-backed checkpoint loader over one model home.
pub struct HubCheckpointLoader {
    endpoint: String,
    home: PathBuf,
}

impl HubCheckpointLoader {
    /// The loader over the hub's production endpoint with the model home
    /// resolved from the process environment once.
    ///
    /// The home follows the hub client's precedence at its tag:
    /// `HF_HOME`/`HF_HUB_CACHE`/`HUGGINGFACE_HUB_CACHE`/`XDG_CACHE_HOME` or
    /// `HOME`/the user directory. No variable and no user home is a typed
    /// refusal: the loader never caches under a world-writable directory.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointResolveError::ModelHomeUnset`] when the
    /// environment resolves no model home.
    pub fn from_env() -> Result<Self, CheckpointResolveError> {
        let vars: HashMap<String, String> = std::env::vars_os()
            .map(|(key, value)| {
                (
                    key.to_string_lossy().into_owned(),
                    value.to_string_lossy().into_owned(),
                )
            })
            .collect();
        let user_home = std::env::var_os("HOME").map(PathBuf::from);
        Ok(Self::with_settings(
            HUB_ENDPOINT,
            model_home(&vars, user_home.as_deref())?,
        ))
    }

    /// The loader over an explicit endpoint and model home. The endpoint
    /// override exists so tests point the loader at a loopback hub they
    /// start themselves; nothing reads it from the environment.
    pub fn with_settings(endpoint: impl Into<String>, home: impl Into<PathBuf>) -> Self {
        Self {
            endpoint: endpoint.into(),
            home: home.into(),
        }
    }

    /// The model home this loader settles into.
    pub fn home(&self) -> &Path {
        &self.home
    }

    fn client(&self) -> Result<HFClientSync, CheckpointResolveError> {
        HFClient::builder()
            .endpoint(self.endpoint.clone())
            .cache_dir(self.home.clone())
            .build_sync()
            .map_err(|source| CheckpointResolveError::ClientUnavailable {
                source: Box::new(source),
            })
    }

    fn settle_remote(
        &self,
        reference: &str,
        revision: &Revision,
        files: &[&str],
    ) -> Result<PathBuf, CheckpointResolveError> {
        let (owner, name) = parse_reference(reference)?;
        let folder = repository_folder(reference)?;
        let commit = match revision {
            Revision::Latest => self.resolve_revision(owner, name, reference, None)?,
            Revision::Pinned(pin) => {
                validate_revision_pin(pin)?;
                if is_full_sha(pin) {
                    pin.clone()
                } else {
                    match read_ref(&self.home, &folder, pin, reference)? {
                        Some(recorded) => recorded,
                        None => {
                            let resolved =
                                self.resolve_revision(owner, name, reference, Some(pin))?;
                            write_ref(&self.home, &folder, pin, &resolved)?;
                            resolved
                        }
                    }
                }
            }
        };

        let snapshot = snapshot_dir(&self.home, &folder, &commit);
        for file in files {
            validate_file_name(file)?;
            if !snapshot.join(file).exists() {
                self.fetch(owner, name, reference, &commit, file)?;
            }
        }
        Ok(snapshot)
    }

    /// Fetch one file from `reference` at `revision` and return its bytes.
    ///
    /// The file is settled into the model home as any checkpoint file is and
    /// read back from the settled snapshot; the download's lifecycle is the
    /// hub client's.
    ///
    /// # Errors
    ///
    /// As [`CheckpointLoader::settle`].
    pub fn fetch_file(
        &self,
        reference: &str,
        file: &str,
        revision: &Revision,
    ) -> Result<Vec<u8>, CheckpointResolveError> {
        let snapshot = self.settle_remote(reference, revision, &[file])?;
        let path = snapshot.join(file);
        std::fs::read(&path).map_err(|source| CheckpointResolveError::HomeIo { path, source })
    }

    /// Resolve a revision — `None` is the reference's head, the one request
    /// an unpinned source pays — to the commit sha the hub names. A revision
    /// the hub does not carry, like a reference the hub does not hold, is a
    /// typed refusal naming the source, the revision and the home. The sha
    /// the hub reports is validated as a full 40-hex sha before it reaches a
    /// path join, by the same guard that reads the home's `refs` records.
    fn resolve_revision(
        &self,
        owner: &str,
        name: &str,
        reference: &str,
        revision: Option<&str>,
    ) -> Result<String, CheckpointResolveError> {
        let repo = self.client()?.model(owner, name);
        let info = match revision {
            Some(revision) => repo.info().revision(revision).send(),
            None => repo.info().send(),
        }
        .map_err(|error| self.resolve_refusal(reference, revision.unwrap_or("latest"), error))?;
        let sha = info
            .sha
            .ok_or_else(|| CheckpointResolveError::UnresolvedRevision {
                reference: reference.to_string(),
                revision: revision.unwrap_or("latest").to_string(),
                home: self.home.clone(),
            })?;
        validated_commit(&sha, reference, revision.unwrap_or("latest"), &self.home)
    }

    fn fetch(
        &self,
        owner: &str,
        name: &str,
        reference: &str,
        commit: &str,
        file: &str,
    ) -> Result<(), CheckpointResolveError> {
        self.client()?
            .model(owner, name)
            .download_file()
            .filename(file.to_string())
            .revision(commit)
            .send()
            .map(|_| ())
            .map_err(|source| CheckpointResolveError::FetchFailed {
                reference: reference.to_string(),
                revision: commit.to_string(),
                home: self.home.clone(),
                source: Box::new(source),
            })
    }

    fn resolve_refusal(
        &self,
        reference: &str,
        revision: &str,
        error: HFError,
    ) -> CheckpointResolveError {
        match error {
            HFError::RevisionNotFound { .. } | HFError::RepoNotFound { .. } => {
                CheckpointResolveError::UnresolvedRevision {
                    reference: reference.to_string(),
                    revision: revision.to_string(),
                    home: self.home.clone(),
                }
            }
            source => CheckpointResolveError::FetchFailed {
                reference: reference.to_string(),
                revision: revision.to_string(),
                home: self.home.clone(),
                source: Box::new(source),
            },
        }
    }
}

impl CheckpointLoader for HubCheckpointLoader {
    fn name(&self) -> &str {
        HUB_LOADER_NAME
    }

    fn settle(
        &self,
        source: &CheckpointSource,
        files: &[&str],
    ) -> Result<PathBuf, CheckpointResolveError> {
        match source {
            CheckpointSource::Local { path } => settle_local(path, files),
            CheckpointSource::Remote {
                reference,
                revision,
            } => self.settle_remote(reference, revision, files),
        }
    }
}

#[cfg(test)]
mod tests;
