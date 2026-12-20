//! The server's startup configuration, read from its environment.
//!
//! Exposure and authentication are decided in one place: the bind defaults to
//! loopback, and an address that leaves loopback without a configured token
//! refuses startup rather than serving unauthenticated.

use std::ffi::OsString;
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;

/// The environment variable naming the checkpoint directory the engine loads.
pub const CHECKPOINT_VAR: &str = "WHISPER_CHECKPOINT";

/// The environment variable naming the detector weights file.
pub const DETECTOR_WEIGHTS_VAR: &str = "VOICE_ACTIVITY_BASELINE_WEIGHTS";

/// The environment variable overriding the bind address.
pub const BIND_VAR: &str = "COLCHEIA_BIND";

/// The environment variable carrying the optional static bearer token.
pub const TOKEN_VAR: &str = "COLCHEIA_API_TOKEN";

/// The bind address used when [`BIND_VAR`] is unset.
pub const DEFAULT_BIND: SocketAddr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8000);

/// The startup configuration.
#[derive(Clone, PartialEq, Eq)]
pub struct Config {
    /// The directory holding the checkpoint's files.
    pub checkpoint: PathBuf,
    /// The file holding the detector weights.
    pub detector_weights: PathBuf,
    /// The address the listener binds.
    pub bind: SocketAddr,
    /// The bearer token every request must carry, when one is configured.
    pub api_token: Option<String>,
}

impl fmt::Debug for Config {
    /// Reports whether a token is configured, never the token itself.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("checkpoint", &self.checkpoint)
            .field("detector_weights", &self.detector_weights)
            .field("bind", &self.bind)
            .field("api_token_configured", &self.api_token.is_some())
            .finish()
    }
}

impl Config {
    /// Read the configuration from the process environment.
    ///
    /// # Errors
    ///
    /// [`ConfigError::MissingCheckpoint`] when [`CHECKPOINT_VAR`] is unset,
    /// [`ConfigError::MissingDetectorWeights`] when [`DETECTOR_WEIGHTS_VAR`] is unset,
    /// [`ConfigError::InvalidBind`] when [`BIND_VAR`] is set and is not an
    /// `address:port` pair, and
    /// [`ConfigError::ExposureWithoutAuthentication`] when the bind leaves
    /// loopback and [`TOKEN_VAR`] is unset or empty.
    pub fn from_env() -> Result<Self, ConfigError> {
        Self::from_values(
            std::env::var_os(CHECKPOINT_VAR).map(PathBuf::from),
            std::env::var_os(DETECTOR_WEIGHTS_VAR).map(PathBuf::from),
            std::env::var_os(BIND_VAR),
            std::env::var_os(TOKEN_VAR),
        )
    }

    /// Read the configuration from values, `None` standing for unset.
    ///
    /// # Errors
    ///
    /// The same as [`Config::from_env`].
    pub fn from_values(
        checkpoint: Option<PathBuf>,
        detector_weights: Option<PathBuf>,
        bind: Option<OsString>,
        token: Option<OsString>,
    ) -> Result<Self, ConfigError> {
        let checkpoint = checkpoint.ok_or(ConfigError::MissingCheckpoint)?;
        let detector_weights = detector_weights.ok_or(ConfigError::MissingDetectorWeights)?;

        let bind = match bind {
            Some(value) => value
                .to_str()
                .and_then(|value| value.parse().ok())
                .ok_or_else(|| ConfigError::InvalidBind {
                    value: value.to_string_lossy().into_owned(),
                })?,
            None => DEFAULT_BIND,
        };

        let api_token = token
            .map(|token| token.to_string_lossy().into_owned())
            .filter(|token| !token.is_empty());

        if !bind.ip().is_loopback() && api_token.is_none() {
            return Err(ConfigError::ExposureWithoutAuthentication { bind });
        }

        Ok(Self {
            checkpoint,
            detector_weights,
            bind,
            api_token,
        })
    }
}

/// Why the startup configuration was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConfigError {
    /// The checkpoint directory was not named.
    MissingCheckpoint,
    /// The detector weights file was not named.
    MissingDetectorWeights,
    /// The bind value is not an `address:port` pair.
    InvalidBind {
        /// The rejected value.
        value: String,
    },
    /// A non-loopback bind was named without a token.
    ExposureWithoutAuthentication {
        /// The bind that would have exposed the server.
        bind: SocketAddr,
    },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigError::MissingCheckpoint => write!(
                f,
                "{CHECKPOINT_VAR} is not set: name the directory holding the checkpoint"
            ),
            ConfigError::MissingDetectorWeights => write!(
                f,
                "{DETECTOR_WEIGHTS_VAR} is not set: name the detector weights file"
            ),
            ConfigError::InvalidBind { value } => write!(
                f,
                "{BIND_VAR} value {value:?} is not an address:port pair"
            ),
            ConfigError::ExposureWithoutAuthentication { bind } => write!(
                f,
                "refusing to bind {bind} without {TOKEN_VAR}: a non-loopback bind requires a bearer token"
            ),
        }
    }
}

impl std::error::Error for ConfigError {}

#[cfg(test)]
mod tests {
    use super::*;

    const CHECKPOINT: &str = "/models/whisper-large-v3-turbo";

    #[test]
    fn config_defaults_are_loopback() {
        // Arrange
        let checkpoint = Some(PathBuf::from(CHECKPOINT));
        let detector_weights = Some(PathBuf::from("/models/voice-activity.safetensors"));

        // Act
        let config = Config::from_values(checkpoint, detector_weights, None, None)
            .expect("the defaults are valid");

        // Assert
        assert_eq!(config.bind, SocketAddr::from(([127, 0, 0, 1], 8000)));
        assert_eq!(config.api_token, None);
    }

    #[test]
    fn config_requires_detector_weights() {
        let error = Config::from_values(Some(PathBuf::from(CHECKPOINT)), None, None, None)
            .expect_err("the detector weights file is required");

        assert_eq!(error, ConfigError::MissingDetectorWeights);
        assert_eq!(
            error.to_string(),
            "VOICE_ACTIVITY_BASELINE_WEIGHTS is not set: name the detector weights file"
        );
    }

    #[test]
    fn non_loopback_without_token_refuses_startup() {
        // Arrange
        let weights = || Some(PathBuf::from("/models/voice-activity.safetensors"));
        let checkpoint = || Some(PathBuf::from(CHECKPOINT));
        let exposed = OsString::from("0.0.0.0:8000");

        // Act
        let error = Config::from_values(checkpoint(), weights(), Some(exposed.clone()), None)
            .expect_err("an exposed bind without a token is refused");

        // Assert
        assert_eq!(
            error,
            ConfigError::ExposureWithoutAuthentication {
                bind: SocketAddr::from(([0, 0, 0, 0], 8000)),
            }
        );
        assert_eq!(
            error.to_string(),
            "refusing to bind 0.0.0.0:8000 without COLCHEIA_API_TOKEN: a non-loopback bind requires a bearer token"
        );
        assert_eq!(
            Config::from_values(
                checkpoint(),
                weights(),
                Some(OsString::from("0.0.0.0:8000")),
                Some(OsString::new())
            )
            .expect_err("an empty token counts as unset, so the exposed bind is refused"),
            ConfigError::ExposureWithoutAuthentication {
                bind: SocketAddr::from(([0, 0, 0, 0], 8000)),
            }
        );
        assert!(Config::from_values(
            checkpoint(),
            weights(),
            Some(exposed),
            Some(OsString::from("token"))
        )
        .expect("a token admits the same bind")
        .api_token
        .is_some());
    }
}
