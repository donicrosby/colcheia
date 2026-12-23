//! The loader trait: the loader/downloader seam the checkpoint resolution is
//! written against. A loader knows nothing about weights — it settles a
//! source into the checkpoint directory the architecture's own loader
//! consumes and returns that directory.

use std::path::PathBuf;

use crate::checkpoint::CheckpointSource;
use crate::error::CheckpointResolveError;

/// A checkpoint loader settles a checkpoint source into the directory the
/// architecture reads.
///
/// One contract: given a source and the declared file names, make those
/// files present and return the checkpoint directory, as a typed result.
/// A [`CheckpointSource::Local`] is read directly — checked to exist and to
/// carry every declared file, never contacted remotely. A
/// [`CheckpointSource::Remote`] settles the revision, consults the model
/// home, and fetches only the declared files that are absent.
///
/// The trait is the seam behind which a loader for another source — another
/// host, a plain `https://` directory, an object store — registers without a
/// change to the executor or the source type.
pub trait CheckpointLoader: Send + Sync {
    /// The open name this loader registers under.
    fn name(&self) -> &str;

    /// Settle `source`, ensuring every file in `files` is present in the
    /// returned directory.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointResolveError`] naming the refusal: a local path
    /// that is missing or lacks a declared file is refused before any
    /// request; an unknown revision, a refused fetch or an unsafe path
    /// component is refused with the source, the revision and the home
    /// named.
    fn settle(
        &self,
        source: &CheckpointSource,
        files: &[&str],
    ) -> Result<PathBuf, CheckpointResolveError>;
}

/// Settle a local source: the path must exist, be a directory, and carry
/// every declared file. The check runs before any remote contact — a local
/// path never fetches.
pub(crate) fn settle_local(
    path: &std::path::Path,
    files: &[&str],
) -> Result<PathBuf, CheckpointResolveError> {
    if !path.is_dir() {
        return Err(CheckpointResolveError::LocalUnavailable {
            path: path.to_path_buf(),
        });
    }
    for file in files {
        crate::checkpoints::home::validate_file_name(file)?;
        if !path.join(file).is_file() {
            return Err(CheckpointResolveError::LocalFileMissing {
                path: path.to_path_buf(),
                file: (*file).to_string(),
            });
        }
    }
    Ok(path.to_path_buf())
}
