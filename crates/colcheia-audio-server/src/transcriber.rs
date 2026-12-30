use std::{path::PathBuf, sync::Mutex};

use colcheia::{
    long_form_setup, transcribe_long_form, transcribe_long_form_reporting, LongFormPieces,
};
use colcheia_executor::{ArchitectureId, EngineStartup};
use colcheia_executor::{LongFormOptions, LongFormTimingEvent, TranscribedSegment};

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
        .map_err(|_| ApiError::internal())?;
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
