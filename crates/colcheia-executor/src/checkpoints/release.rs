//! The generic release HTTP fetch: the GitHub releases API document, the
//! named asset's download URL and the asset's bytes.
//!
//! Every function takes plain owner/repo/tag/asset strings and knows no
//! checkpoint model: a checkpoint with a release component composes this
//! module the way the detector-weights resolution does.

use std::io::Read;

use url::Url;

/// What failed a release asset fetch: a non-success HTTP status, a response
/// that is not a release document with an asset list, a release without the
/// named asset, a release naming two assets the same, or a request that did
/// not complete.
#[derive(Debug, thiserror::Error)]
pub enum ReleaseAssetError {
    /// The GitHub releases API answered a release fetch with a status that
    /// is not a success: a missing release or a private asset (404), a
    /// refusal (403), a rate limit, or another non-success status.
    #[error(
        "fetching the detector weights release asset `{asset}` of `{owner}/{repo}` at tag `{tag}` answered HTTP status {status}"
    )]
    Status {
        /// The repository's owner.
        owner: String,
        /// The repository's name.
        repo: String,
        /// The release's tag.
        tag: String,
        /// The asset's file name.
        asset: String,
        /// The HTTP status the response carried.
        status: u16,
    },
    /// The GitHub releases API's release document is not a JSON object
    /// carrying an asset list.
    #[error(
        "the GitHub release `{owner}/{repo}` at tag `{tag}` is not a release document with an asset list"
    )]
    InvalidResponse {
        /// The repository's owner.
        owner: String,
        /// The repository's name.
        repo: String,
        /// The release's tag.
        tag: String,
    },
    /// The release carries no asset with the named file name.
    #[error("the GitHub release `{owner}/{repo}` at tag `{tag}` has no asset named `{asset}`")]
    AssetAbsent {
        /// The repository's owner.
        owner: String,
        /// The repository's name.
        repo: String,
        /// The release's tag.
        tag: String,
        /// The asset's file name.
        asset: String,
    },
    /// The release names more than one asset with the same file name.
    #[error(
        "the GitHub release `{owner}/{repo}` at tag `{tag}` names more than one asset named `{asset}`"
    )]
    AssetDuplicated {
        /// The repository's owner.
        owner: String,
        /// The repository's name.
        repo: String,
        /// The release's tag.
        tag: String,
        /// The asset's file name.
        asset: String,
    },
    /// Sending a release request or reading its response failed.
    #[error(
        "fetching the detector weights release asset `{asset}` of `{owner}/{repo}` at tag `{tag}` failed: {source}"
    )]
    Fetch {
        /// The repository's owner.
        owner: String,
        /// The repository's name.
        repo: String,
        /// The release's tag.
        tag: String,
        /// The asset's file name.
        asset: String,
        /// The failure that broke the request or the response read.
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
}

/// The GitHub releases API URL of the release `tag` of `owner/repo`.
pub(crate) fn release_api_url(owner: &str, repo: &str, tag: &str) -> String {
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
pub(crate) fn release_asset_url(
    release_json: &str,
    owner: &str,
    repo: &str,
    tag: &str,
    asset: &str,
) -> Result<String, ReleaseAssetError> {
    let invalid = || ReleaseAssetError::InvalidResponse {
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
        return Err(ReleaseAssetError::AssetAbsent {
            owner: owner.to_string(),
            repo: repo.to_string(),
            tag: tag.to_string(),
            asset: asset.to_string(),
        });
    };
    if matching.next().is_some() {
        return Err(ReleaseAssetError::AssetDuplicated {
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
    fn get_json(&self, url: &str) -> Result<String, ReleaseAssetError>;
    /// Fetch `url` and return its response body as bytes.
    fn get_bytes(&self, url: &str) -> Result<Vec<u8>, ReleaseAssetError>;
}

/// The [`ReleaseHttp`] the production release fetch sends its requests
/// through: the reqwest blocking client and the coordinates its errors name.
pub(crate) struct ReqwestReleaseHttp<'a> {
    pub(crate) client: reqwest::blocking::Client,
    pub(crate) owner: &'a str,
    pub(crate) repo: &'a str,
    pub(crate) tag: &'a str,
    pub(crate) asset: &'a str,
}

impl ReleaseHttp for ReqwestReleaseHttp<'_> {
    fn get_json(&self, url: &str) -> Result<String, ReleaseAssetError> {
        let response = self.client.get(url).send().map_err(|source| {
            release_fetch_error(source, self.owner, self.repo, self.tag, self.asset)
        })?;
        let response = check_release_status(response, self.owner, self.repo, self.tag, self.asset)?;
        response.text().map_err(|source| {
            release_fetch_error(source, self.owner, self.repo, self.tag, self.asset)
        })
    }

    fn get_bytes(&self, url: &str) -> Result<Vec<u8>, ReleaseAssetError> {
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

/// `response` when its status is a success; the typed refusal naming the
/// status otherwise.
pub(crate) fn check_release_status(
    response: reqwest::blocking::Response,
    owner: &str,
    repo: &str,
    tag: &str,
    asset: &str,
) -> Result<reqwest::blocking::Response, ReleaseAssetError> {
    let status = response.status();
    if status.is_success() {
        Ok(response)
    } else {
        Err(ReleaseAssetError::Status {
            owner: owner.to_string(),
            repo: repo.to_string(),
            tag: tag.to_string(),
            asset: asset.to_string(),
            status: status.as_u16(),
        })
    }
}

/// The typed failure of a release request that did not complete.
pub(crate) fn release_fetch_error(
    source: impl std::error::Error + Send + Sync + 'static,
    owner: &str,
    repo: &str,
    tag: &str,
    asset: &str,
) -> ReleaseAssetError {
    ReleaseAssetError::Fetch {
        owner: owner.to_string(),
        repo: repo.to_string(),
        tag: tag.to_string(),
        asset: asset.to_string(),
        source: Box::new(source),
    }
}
