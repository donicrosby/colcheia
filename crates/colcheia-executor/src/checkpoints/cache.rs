//! The generic cache store: the cache file a source resolves to, the cached
//! bytes read from it, and the temp-file-and-rename atomic store that writes
//! it.
//!
//! Every function takes plain path strings and knows no checkpoint model: the
//! composition layer decides whether and when to read or store a copy, and
//! re-fetches on a miss.

use std::io::Write;
use std::path::{Path, PathBuf};

/// What failed a cache store: creating the directory, the temporary file,
/// writing or persisting it.
#[derive(Debug, thiserror::Error)]
pub enum WeightsCacheError {
    /// Storing the resolved bytes in the cache failed.
    #[error("storing the detector weights cache file `{}` failed", path.display())]
    Store {
        /// The cache file the bytes were stored at.
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

/// Where the bytes a fetch returned came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyOrigin {
    /// Fetched from the source during this resolution.
    Fetched,
    /// Read from the cache file an earlier resolution stored.
    Cached,
}

/// The cache file of a source: `<kind>/<repository key>/<reference>/<file>`.
/// `repository_key` is the source's repository path under the kind — its
/// host and repository segments, joined — so two hosts or two repositories
/// holding the same file never share a cache file.
pub fn cache_file_for(kind: &str, repository_key: &Path, reference: &str, file: &str) -> PathBuf {
    PathBuf::from(kind)
        .join(repository_key)
        .join(reference)
        .join(file)
}

/// The cached bytes at `path`, when a cache file exists there. An absent or
/// unreadable file is a cache miss: the source is fetched again.
pub fn read_cached(path: &Path) -> Option<Vec<u8>> {
    std::fs::read(path).ok()
}

/// Store `bytes` at the cache file `path`, through a temporary file created
/// beside it and renamed into place once the bytes are whole. A failed
/// store removes the temporary file and leaves no cache file.
pub fn store_cached(path: &Path, bytes: Vec<u8>) -> Result<Vec<u8>, WeightsCacheError> {
    let parent = match path.parent() {
        Some(parent) => parent.to_path_buf(),
        None => {
            return Err(WeightsCacheError::Store {
                path: path.to_path_buf(),
                source: std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "the cache file names no directory",
                ),
            });
        }
    };
    std::fs::create_dir_all(&parent).map_err(|source| WeightsCacheError::Store {
        path: path.to_path_buf(),
        source,
    })?;
    let mut file =
        tempfile::NamedTempFile::new_in(&parent).map_err(|source| WeightsCacheError::Store {
            path: path.to_path_buf(),
            source,
        })?;
    file.write_all(&bytes)
        .map_err(|source| WeightsCacheError::Store {
            path: path.to_path_buf(),
            source,
        })?;
    file.persist(path)
        .map_err(|error| WeightsCacheError::Store {
            path: path.to_path_buf(),
            source: error.error,
        })?;
    Ok(bytes)
}
