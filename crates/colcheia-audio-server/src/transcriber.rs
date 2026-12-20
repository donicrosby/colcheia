use std::sync::Mutex;

use burn::tensor::Device;
use colcheia_whisper::config::{WhisperCheckpointConfig, WhisperPreprocessorConfig};
use colcheia_whisper::{transcribe_long_form, LongFormOptions, LongFormPieces, TranscribedSegment};

use crate::config::Config;
use crate::error::ApiError;
use crate::intake::DecodedAudio;
use crate::validate::TranscriptionOptions;
use crate::Transcriber;

/// Long-form transcription loaded from the server configuration.
pub struct LongFormTranscriber {
    pieces: Mutex<LongFormPieces>,
    checkpoint: WhisperCheckpointConfig,
    options: LongFormOptions,
}

impl LongFormTranscriber {
    /// Load the detector, checkpoint, and preprocessing record for the device.
    ///
    /// # Errors
    ///
    /// Returns an error when a checkpoint file or detector weights cannot be
    /// read or do not match the engine.
    pub fn load(
        device: &Device,
        config: &Config,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let checkpoint = WhisperCheckpointConfig::from_checkpoint_dir(&config.checkpoint)?;
        let preprocessor = WhisperPreprocessorConfig::from_checkpoint_dir(&config.checkpoint)?;
        let pieces = LongFormPieces::load(
            device,
            &config.detector_weights,
            config.checkpoint.join("model.safetensors"),
            &checkpoint,
            &preprocessor,
        )?;
        Ok(Self {
            pieces: Mutex::new(pieces),
            checkpoint,
            options: LongFormOptions::default(),
        })
    }
}

impl Transcriber for LongFormTranscriber {
    fn transcribe(
        &self,
        audio: &DecodedAudio,
        _options: &TranscriptionOptions,
    ) -> Result<Vec<TranscribedSegment>, ApiError> {
        let mut pieces = self.pieces.lock().map_err(|_| ApiError::internal())?;
        let LongFormPieces {
            detector,
            encoder,
            decoder,
            frontend,
        } = &mut *pieces;
        transcribe_long_form(
            detector,
            encoder,
            decoder,
            frontend,
            &self.checkpoint,
            &audio.samples,
            self.options,
        )
        .map_err(|_| ApiError::internal())
    }
}
