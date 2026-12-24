use std::sync::Mutex;

use colcheia::{transcribe_long_form, LongFormPieces};
use colcheia_executor::{ArchitectureId, EngineStartup};
use colcheia_executor::{LongFormOptions, TranscribedSegment};

use crate::error::ApiError;
use crate::intake::DecodedAudio;
use crate::validate::TranscriptionOptions;
use crate::Transcriber;
use colcheia::architecture::whisper::{WhisperArchitecture, WhisperEngine};

/// Long-form transcription over an engine the executor started.
pub struct LongFormTranscriber {
    startup: Mutex<EngineStartup>,
    id: ArchitectureId,
    options: LongFormOptions,
    logit_margins: Option<PathBuf>,
}

impl LongFormTranscriber {
    /// Build the transcriber over the engine `startup` resolves under `id`.
    pub fn new(startup: EngineStartup, id: ArchitectureId, logit_margins: Option<PathBuf>) -> Self {
        Self {
            startup: Mutex::new(startup),
            id,
            options: LongFormOptions::default(),
            logit_margins,
        }
    }
}

impl Transcriber for LongFormTranscriber {
    fn transcribe(
        &self,
        audio: &DecodedAudio,
        _options: &TranscriptionOptions,
    ) -> Result<Vec<TranscribedSegment>, ApiError> {
        let mut startup = self.startup.lock().map_err(|_| ApiError::internal())?;
        let engine = startup
            .engine::<WhisperArchitecture>(&self.id)
            .map_err(|_| ApiError::internal())?;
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
            self.options,
            self.logit_margins.clone(),
        )
        .map_err(|_| ApiError::internal())
    }
}
