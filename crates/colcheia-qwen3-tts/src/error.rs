use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("could not read {file}: {message}")]
    Io { file: &'static str, message: String },
    #[error("invalid JSON in {file} at {path}: {message}")]
    Json {
        file: &'static str,
        path: String,
        message: String,
    },
    #[error("unsupported value in {file} at {key}: {value} ({reason})")]
    Unsupported {
        file: &'static str,
        key: String,
        value: String,
        reason: &'static str,
    },
    #[error("missing required value in {file} at {key}")]
    Missing { file: &'static str, key: String },
}

impl ConfigError {
    pub(crate) fn unsupported(
        file: &'static str,
        key: impl Into<String>,
        value: impl ToString,
        reason: &'static str,
    ) -> Self {
        Self::Unsupported {
            file,
            key: key.into(),
            value: value.to_string(),
            reason,
        }
    }

    pub(crate) fn missing(file: &'static str, key: impl Into<String>) -> Self {
        Self::Missing {
            file,
            key: key.into(),
        }
    }
}

pub(crate) fn io_error(file: &'static str, error: std::io::Error) -> ConfigError {
    ConfigError::Io {
        file,
        message: error.to_string(),
    }
}

pub(crate) fn json_error(file: &'static str, path: &str, error: serde_json::Error) -> ConfigError {
    ConfigError::Json {
        file,
        path: path.to_owned(),
        message: error.to_string(),
    }
}
