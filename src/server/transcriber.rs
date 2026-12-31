use std::{path::PathBuf, sync::Mutex};

use colcheia::{
    long_form_setup, transcribe_long_form, transcribe_long_form_reporting, LongFormPieces,
};
use colcheia_executor::{ArchitectureId, EngineStartup};
use colcheia_executor::{LongFormOptions, LongFormTimingEvent, TranscribedSegment};

use crate::server::error::ApiError;
use crate::server::intake::DecodedAudio;
use crate::server::validate::TranscriptionOptions;
use crate::server::Transcriber;
use colcheia::architecture::whisper::{WhisperArchitecture, WhisperEngine};

/// The engine lock is poisoned: a thread panicked while holding it, so the
/// engine's retained state is unknown and the request cannot be served.
#[derive(Debug, thiserror::Error)]
#[error("the engine lock is poisoned")]
struct EngineLockPoisoned;

/// Long-form transcription over an engine the executor started.
pub struct LongFormTranscriber {
    startup: Mutex<EngineStartup>,
    id: ArchitectureId,
    options: LongFormOptions,
}

impl LongFormTranscriber {
    /// Build the transcriber over the engine `startup` resolves under `id`.
    pub fn new(startup: EngineStartup, id: ArchitectureId, logit_margins: Option<PathBuf>) -> Self {
        Self {
            startup: Mutex::new(startup),
            id,
            options: LongFormOptions {
                logit_margins,
                ..LongFormOptions::default()
            },
        }
    }
}

impl Transcriber for LongFormTranscriber {
    fn transcribe(
        &self,
        audio: &DecodedAudio,
        _options: &TranscriptionOptions,
    ) -> Result<Vec<TranscribedSegment>, ApiError> {
        let mut startup = self
            .startup
            .lock()
            .map_err(|_| ApiError::internal_with_source(EngineLockPoisoned))?;
        let engine = startup
            .engine::<WhisperArchitecture>(&self.id)
            .map_err(ApiError::internal_with_source)?;
        let WhisperEngine {
            pieces, checkpoint, ..
        } = engine;
        let LongFormPieces {
            detector,
            encoder,
            decoder,
            frontend,
        } = pieces;
        transcribe_long_form(
            detector,
            encoder,
            decoder,
            frontend,
            checkpoint,
            &audio.samples,
            self.options.clone(),
        )
        .map_err(ApiError::internal_with_source)
    }

    fn transcribe_streaming(
        &self,
        audio: &DecodedAudio,
        _options: &TranscriptionOptions,
        sink: &mut dyn FnMut(&[TranscribedSegment]),
    ) -> Result<Vec<TranscribedSegment>, ApiError> {
        let mut startup = self
            .startup
            .lock()
            .map_err(|_| ApiError::internal_with_source(EngineLockPoisoned))?;
        let engine = startup
            .engine::<WhisperArchitecture>(&self.id)
            .map_err(ApiError::internal_with_source)?;
        let WhisperEngine {
            pieces, checkpoint, ..
        } = engine;
        let LongFormPieces {
            detector,
            encoder,
            decoder,
            frontend,
        } = pieces;
        // The reporting entry point takes the raw scoring and decode seams;
        // the engine's own setup binds the loaded pieces into them.
        let observer = std::cell::RefCell::new(|_: LongFormTimingEvent| {});
        let setup = long_form_setup(
            detector,
            encoder,
            decoder,
            frontend,
            checkpoint,
            self.options.logit_margins.clone(),
            &observer,
        )
        .map_err(ApiError::internal_with_source)?;
        let parts = setup.parts;
        transcribe_long_form_reporting(
            &audio.samples,
            checkpoint,
            frontend,
            self.options.clone(),
            parts.score_recording,
            parts.decode_window,
            sink,
        )
        .map_err(ApiError::internal_with_source)
    }
}

#[cfg(test)]
mod tests {
    use axum::http::StatusCode;
    use colcheia_executor::LongFormError;

    use super::*;
    use crate::server::log::FaultLog;
    use crate::server::validate::ResponseFormat;

    /// A short silence at the engine's rate; every test fails before the
    /// samples are read.
    fn audio() -> DecodedAudio {
        DecodedAudio {
            samples: vec![0.0; 16_000],
            rate: 16_000,
        }
    }

    fn options() -> TranscriptionOptions {
        TranscriptionOptions {
            model: "whisper-1".to_owned(),
            response_format: ResponseFormat::Json,
            stream: false,
        }
    }

    fn startup() -> EngineStartup {
        EngineStartup::new().expect("the environment resolves a model home")
    }

    /// Capture the `error`-level events emitted while `emit` runs, so a test
    /// reads a fault line the way an operator would.
    fn captured(emit: impl FnOnce()) -> String {
        use std::io::Write;
        use std::sync::{Arc, Mutex};

        #[derive(Clone, Default)]
        struct Buffer(Arc<Mutex<Vec<u8>>>);

        impl Write for Buffer {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0
                    .lock()
                    .expect("the log buffer")
                    .extend_from_slice(bytes);
                Ok(bytes.len())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let buffer = Buffer::default();
        let writer = buffer.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(move || writer.clone())
            .with_max_level(tracing::Level::ERROR)
            .with_ansi(false)
            .finish();
        tracing::subscriber::with_default(subscriber, emit);
        let bytes = buffer.0.lock().expect("the log buffer").clone();
        String::from_utf8(bytes).expect("the fault line is utf-8")
    }

    /// The fault line the boundary builds for `error`, as an operator reads it.
    fn fault_line(error: &ApiError) -> String {
        let fault = FaultLog::for_fault(1, 0.0, error).expect("a 500 is a fault");
        captured(|| fault.emit())
    }

    /// A poisoned engine lock still answers the generic internal envelope, and
    /// the fault line names what failed.
    #[test]
    fn a_poisoned_engine_lock_reaches_the_fault_line() {
        let transcriber = LongFormTranscriber::new(startup(), ArchitectureId::new("whisper"), None);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _held = transcriber.startup.lock().expect("the lock is fresh");
            panic!("a thread panicked while holding the engine lock");
        }));

        let error = transcriber
            .transcribe(&audio(), &options())
            .expect_err("a poisoned engine lock fails the request");

        assert_eq!(error.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let line = fault_line(&error);
        assert!(
            line.contains("the engine lock is poisoned"),
            "the fault line names the poisoned lock: {line}"
        );
    }

    /// An engine access that resolves nothing still answers the generic
    /// internal envelope, and the fault line names the refusal.
    #[test]
    fn an_unresolved_engine_reaches_the_fault_line() {
        let transcriber =
            LongFormTranscriber::new(startup(), ArchitectureId::new("whisper-unregistered"), None);

        let error = transcriber
            .transcribe(&audio(), &options())
            .expect_err("an unregistered engine fails the request");

        assert_eq!(error.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let line = fault_line(&error);
        assert!(
            line.contains("unknown architecture `whisper-unregistered`"),
            "the fault line names the engine-access refusal: {line}"
        );
    }

    /// The long-form setup's refusal is carried into the fault line. The setup
    /// runs only over a loaded engine, so this test pins the mapping the
    /// streaming path applies to the setup's own error type.
    #[test]
    fn a_long_form_setup_refusal_reaches_the_fault_line() {
        let error = ApiError::internal_with_source(LongFormError::TimestampRange);

        let line = fault_line(&error);
        assert!(
            line.contains("no_timestamps_token_id"),
            "the fault line names the setup refusal: {line}"
        );
    }
}
