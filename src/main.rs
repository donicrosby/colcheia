//! The `colcheia` binary: settle the startup configuration and
//! the device, then listen.
//!
//! The transcription routes arrive with the endpoint; the startup policy they
//! depend on — the bind address, the optional token and the device — is
//! settled in the library before the listener binds. The model input resolves
//! through the executor: a remote reference fetched into the shared model
//! home, or a local directory read as it stands.
//!
//! The served line has been measured on the ROCm runtime only; the CUDA
//! runtime and the portable CPU runtime are not measured for this server.

#[cfg(not(feature = "engine"))]
use axum::Router;
use std::process::ExitCode;

#[cfg(not(feature = "engine"))]
use colcheia::server::config::Config;
#[cfg(feature = "engine")]
use colcheia::server::startup::Started;
use colcheia::server::startup::StartupError;
#[cfg(feature = "engine")]
use colcheia::server::startup::{start, FacadeRegistry};
#[cfg(all(feature = "engine", not(feature = "fake-engine")))]
use colcheia::server::transcriber::LongFormTranscriber;
#[cfg(feature = "engine")]
use colcheia::server::Transcriber;
#[cfg(feature = "engine")]
use std::sync::Arc;
#[cfg(not(feature = "engine"))]
use tokio::net::TcpListener;

/// The directive set the subscriber installs when `RUST_LOG` names none:
/// everything at `info`, with the hub download client's crates lowered to
/// `warn` so that downloading a model does not flood the log with transfer
/// progress. The four crates are named individually because a blanket `xet`
/// directive would also silence the client's own session lines.
const DEFAULT_FILTER: &str = concat!(
    "info,",
    "xet_client=warn,",
    "xet_data=warn,",
    "xet_runtime=warn,",
    "xet_telemetry=warn",
);

/// The runtime filter the subscriber installs: [`DEFAULT_FILTER`] with the
/// directives `RUST_LOG` names overlaid on it, so that a target `RUST_LOG`
/// does not name keeps its default level. With `RUST_LOG` unset or empty the
/// defaults stand alone. An invalid directive is reported as
/// `ignoring <directive>` and skipped, and the remaining directives still
/// apply.
fn runtime_filter(rust_log: Option<&str>) -> tracing_subscriber::EnvFilter {
    let directives = match rust_log {
        Some(directives) if !directives.trim().is_empty() => {
            format!("{DEFAULT_FILTER},{directives}")
        }
        _ => DEFAULT_FILTER.to_owned(),
    };
    tracing_subscriber::EnvFilter::builder()
        .with_default_directive(tracing_subscriber::filter::LevelFilter::INFO.into())
        .parse_lossy(directives)
}

/// Install the standard full-text subscriber on stdout behind the runtime
/// filter.
fn install_subscriber() {
    let rust_log = std::env::var(tracing_subscriber::EnvFilter::DEFAULT_ENV).ok();
    tracing_subscriber::fmt()
        .with_env_filter(runtime_filter(rust_log.as_deref()))
        .init();
}

fn main() -> ExitCode {
    install_subscriber();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("the async runtime starts");
    let outcome = runtime.block_on(run());
    // A request that reached its deadline may leave an engine call running in
    // a blocking thread; the exit does not wait for it.
    runtime.shutdown_background();
    match outcome {
        Ok(exit) => exit,
        Err(error) => {
            tracing::error!("{}", startup_error_text(&error));
            ExitCode::FAILURE
        }
    }
}

/// The one-line report of a startup failure: the error's own display text and
/// every level of its source chain beneath it, joined with `: `, so the line
/// ends at the root cause. A level whose text the report already ends with is
/// not appended again — a variant that embeds the wrapped error's text in its
/// own prints it once.
fn startup_error_text(error: &(impl std::error::Error + ?Sized)) -> String {
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(level) = source {
        let level_text = level.to_string();
        if !text.ends_with(&level_text) {
            text.push_str(": ");
            text.push_str(&level_text);
        }
        source = level.source();
    }
    text
}

/// Settle the startup configuration and the device, start the served
/// architecture through the executor's registry, then listen.
#[cfg(feature = "engine")]
async fn run() -> Result<ExitCode, StartupError> {
    let mut open_device = colcheia::server::device::first_present_device;
    let started = start(
        std::env::args().collect(),
        &FacadeRegistry,
        &mut open_device,
    )?;
    serve_started(started).await
}

/// Serve the started engine, holding its device for the life of the process.
#[cfg(feature = "engine")]
async fn serve_started(started: Started) -> Result<ExitCode, StartupError> {
    let admission_limits = started
        .config
        .admission_limits()
        .map_err(StartupError::Config)?;
    let intake_limits = started
        .config
        .intake_limits()
        .map_err(StartupError::Config)?;
    #[cfg(not(feature = "fake-engine"))]
    let engine: Arc<dyn Transcriber> = Arc::new(LongFormTranscriber::new(
        started.startup,
        started.id,
        started.config.logit_margins,
    ));
    #[cfg(feature = "fake-engine")]
    let engine: Arc<dyn Transcriber> = started.engine;
    let listener = tokio::net::TcpListener::bind(started.config.bind)
        .await
        .map_err(StartupError::Listener)?;
    #[cfg(not(feature = "fake-engine"))]
    eprintln!(
        "colcheia listening on {} on {:?}",
        started.config.bind, started.device
    );
    #[cfg(feature = "fake-engine")]
    eprintln!("colcheia listening on {}", started.config.bind);
    let auth = match &started.config.api_token {
        Some(token) => colcheia::server::auth::Auth::authed(token.as_str().into()),
        None => colcheia::server::auth::Auth::unauthed(),
    };
    let shutdown = colcheia::server::shutdown::Shutdown::new();
    let router = colcheia::server::router_with_limits(
        engine,
        auth,
        colcheia::server::admit::Admission::new(admission_limits, shutdown.clone()),
        intake_limits,
    );
    colcheia::server::shutdown::serve(listener, router, shutdown)
        .await
        .map(exit_code)
        .map_err(StartupError::Listener)
}

/// Keep the listener available without loading the inference engine.
#[cfg(not(feature = "engine"))]
async fn run() -> Result<ExitCode, StartupError> {
    let config = Config::parse_args(std::env::args().collect()).map_err(StartupError::Arguments)?;
    config
        .ensure_authenticated_if_exposed()
        .map_err(StartupError::Config)?;
    config.admission_limits().map_err(StartupError::Config)?;
    config.intake_limits().map_err(StartupError::Config)?;
    let listener = TcpListener::bind(config.bind)
        .await
        .map_err(StartupError::Listener)?;
    eprintln!("colcheia listening on {}", config.bind);
    let shutdown = colcheia::server::shutdown::Shutdown::new();
    colcheia::server::shutdown::serve(listener, Router::new(), shutdown)
        .await
        .map(exit_code)
        .map_err(StartupError::Listener)
}

/// The process exit status for how the serving loop stopped: a termination
/// signal exits success, an engine fault exits failure so the deployment's
/// restart policy starts a fresh process.
fn exit_code(stop: colcheia::server::shutdown::Stop) -> ExitCode {
    match stop {
        colcheia::server::shutdown::Stop::Signaled => ExitCode::SUCCESS,
        colcheia::server::shutdown::Stop::Fault => ExitCode::FAILURE,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use colcheia_executor::{ArchitectureId, ExecutorError};
    use tracing::Level;

    /// An error whose display text is a fixed label and whose source chain is
    /// as deep as it is built.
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

    /// The report joins the error's own display text and every level of its
    /// source chain with `: `, so the line ends at the root cause.
    #[test]
    fn the_report_joins_every_level_of_the_source_chain() {
        let bottom = Chained {
            text: "bottom",
            source: None,
        };
        let middle = Chained {
            text: "middle",
            source: Some(Box::new(bottom)),
        };
        let top = Chained {
            text: "top",
            source: Some(Box::new(middle)),
        };

        assert_eq!(startup_error_text(&top), "top: middle: bottom");
    }

    /// An error whose display text embeds its source's text, written
    /// `"<stage>: <source>"` — the shape every `StartupError` variant's
    /// display text has.
    #[derive(Debug)]
    struct Stage {
        text: &'static str,
        source: Option<Box<Stage>>,
    }

    impl std::fmt::Display for Stage {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(self.text)?;
            if let Some(source) = &self.source {
                write!(f, ": {source}")?;
            }
            Ok(())
        }
    }

    impl std::error::Error for Stage {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            self.source
                .as_deref()
                .map(|source| source as &(dyn std::error::Error + 'static))
        }
    }

    /// A stage that embeds its source's text in its own display text is
    /// reported once: the walk does not append a level the report already
    /// ends with.
    #[test]
    fn a_stage_that_embeds_its_source_reports_it_once() {
        let inner = Stage {
            text: "inner",
            source: None,
        };
        let stage = Stage {
            text: "stage",
            source: Some(Box::new(inner)),
        };

        assert_eq!(startup_error_text(&stage), "stage: inner");
    }

    /// A startup failure reports the whole chain of the failure it wraps, each
    /// level once: the line carries the engine load refusal and ends at the
    /// checkpoint read failure beneath it.
    #[test]
    fn a_startup_error_reports_the_whole_chain() {
        let bottom = Chained {
            text: "reading the checkpoint configuration refused",
            source: None,
        };
        let middle = Chained {
            text: "the checkpoint configuration is absent",
            source: Some(Box::new(bottom)),
        };
        let error = StartupError::Engine(ExecutorError::ArchitectureLoad {
            id: ArchitectureId::new("whisper"),
            source: Box::new(middle),
        });

        assert_eq!(
            startup_error_text(&error),
            "the engine could not be loaded: failed to load architecture `whisper`: the checkpoint configuration is absent: reading the checkpoint configuration refused"
        );
    }

    /// Run `check` with the subscriber the binary installs under `rust_log`.
    fn with_filter(rust_log: Option<&str>, check: impl FnOnce()) {
        let subscriber = tracing_subscriber::fmt()
            .with_env_filter(runtime_filter(rust_log))
            .finish();
        tracing::subscriber::with_default(subscriber, check);
    }

    #[test]
    fn the_default_silences_the_hub_download_client() {
        with_filter(None, || {
            assert!(!tracing::event_enabled!(
                target: "xet_client::cas_client",
                Level::INFO
            ));
            assert!(!tracing::event_enabled!(target: "xet_data", Level::INFO));
            assert!(!tracing::event_enabled!(target: "xet_runtime", Level::INFO));
            assert!(!tracing::event_enabled!(target: "xet_telemetry", Level::INFO));
            assert!(tracing::event_enabled!(target: "xet::xet_session", Level::INFO));
            assert!(tracing::event_enabled!(
                target: "colcheia",
                Level::INFO
            ));
        });
    }

    #[test]
    fn a_rust_log_directive_restores_the_hub_download_client() {
        with_filter(Some("xet_client=info"), || {
            assert!(tracing::event_enabled!(
                target: "xet_client::cas_client",
                Level::INFO
            ));
            assert!(tracing::event_enabled!(
                target: "colcheia",
                Level::INFO
            ));
            assert!(!tracing::event_enabled!(target: "xet_data", Level::INFO));
            assert!(!tracing::event_enabled!(target: "xet_runtime", Level::INFO));
            assert!(!tracing::event_enabled!(target: "xet_telemetry", Level::INFO));
        });
    }

    #[test]
    fn an_invalid_directive_leaves_the_valid_ones_applied() {
        with_filter(Some("garbage==,info"), || {
            assert!(tracing::event_enabled!(
                target: "colcheia",
                Level::INFO
            ));
        });
    }
}
