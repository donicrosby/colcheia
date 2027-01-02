//! The fake transcription engine the `fake-engine` build serves: the test
//! fake from `colcheia-test-backends`, adapted to the server's [`Transcriber`].

use colcheia_executor::TranscribedSegment;
use colcheia_test_backends::FaultOnMarker;

use crate::server::error::ApiError;
use crate::server::intake::DecodedAudio;
use crate::server::validate::TranscriptionOptions;
use crate::server::Transcriber;

impl Transcriber for FaultOnMarker {
    fn transcribe(
        &self,
        _audio: &DecodedAudio,
        _options: &TranscriptionOptions,
    ) -> Result<Vec<TranscribedSegment>, ApiError> {
        self.call().map_err(ApiError::internal_with_source)
    }
}
