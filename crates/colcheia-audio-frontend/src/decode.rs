//! Container decode: probing and decoding an upload to mono f32 at its own
//! rate, and the streaming decode-and-resample path that resamples to the
//! engine rate as packets decode.
//!
//! The request path never holds the whole clip at its source rate: each
//! packet is downmixed as it decodes and fed to a sinc resampler that holds
//! one input chunk, so only the resampled output accumulates. The duration
//! cap refuses as soon as the running total crosses it, before the rest is
//! decoded.

use std::io::Cursor;

use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::codecs::CodecParameters;
use symphonia::core::errors::Error as DecodeFailure;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::{MediaSourceStream, MediaSourceStreamOptions};
use symphonia::core::meta::MetadataOptions;

use crate::resample::{StreamingResampler, ENGINE_RATE};

/// Why an upload was refused.
#[derive(Debug, PartialEq)]
pub enum DecodeError {
    /// The bytes cannot become audio. The detail names the cause and is kept
    /// for the caller's log; the wire response uses a fixed message.
    Unsupported { detail: String },
    /// The decoded duration crossed the cap.
    TooLong {
        seconds: f64,
        limit_seconds: f64,
        packets_consumed: usize,
    },
    /// The resampler failed on audio that decoded.
    ResampleFailed,
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported { detail } => write!(f, "unsupported audio: {detail}"),
            Self::TooLong {
                seconds,
                limit_seconds,
                packets_consumed,
            } => write!(
                f,
                "audio is too long: {seconds}s decoded exceeds the {limit_seconds}s limit after {packets_consumed} packets"
            ),
            Self::ResampleFailed => f.write_str("the resampler failed on decoded audio"),
        }
    }
}

impl std::error::Error for DecodeError {}

/// Audio at the engine's rate: mono f32 at [`ENGINE_RATE`].
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedAudio {
    /// The samples, one per frame, in [-1, 1] for every format symphonia
    /// converts from.
    pub samples: Vec<f32>,
    /// The sample rate, in Hz: [`ENGINE_RATE`] for everything the request
    /// path produces; the source rate for what [`decode`] returns.
    pub rate: u32,
}

/// What one [`decode`] or [`decode_and_resample`] call produced.
#[derive(Debug)]
pub struct DecodeOutcome {
    /// The audio.
    pub audio: DecodedAudio,
    /// How many audio packets were consumed before decoding stopped.
    pub packets_consumed: usize,
    /// The largest number of source-rate frames one packet handed over, while
    /// decoding and resampling; the resampler separately holds fewer than one
    /// input chunk of leftover. The whole clip is never held at its source
    /// rate.
    pub peak_source_frames: usize,
}

/// Decode an upload to mono f32 at its own rate.
///
/// This holds the whole clip at its source rate and exists for the tests and
/// for callers that already hold the audio; the request path uses
/// [`decode_and_resample`], which never does.
///
/// # Errors
///
/// - [`DecodeError::Unsupported`] when the bytes cannot become audio.
/// - [`DecodeError::TooLong`] when the decoded duration passes the cap.
pub fn decode(bytes: Vec<u8>, max_duration_seconds: f64) -> Result<DecodeOutcome, DecodeError> {
    let mut samples = Vec::new();
    let mut rate = 0;
    let (packets_consumed, peak_source_frames) =
        run_decoder(bytes, max_duration_seconds, |mono, chunk_rate| {
            rate = chunk_rate;
            samples.extend_from_slice(mono);
            Ok(())
        })?;
    Ok(DecodeOutcome {
        audio: DecodedAudio { samples, rate },
        packets_consumed,
        peak_source_frames,
    })
}

/// Decode an upload and resample it to [`ENGINE_RATE`] as it decodes, so
/// that only the resampled output is held: the source-rate audio exists one
/// packet at a time, and the resampler holds one input chunk.
///
/// Audio already at the engine's rate is kept as it decodes. Every failure
/// to probe or decode is an [`DecodeError::Unsupported`]; the duration cap
/// refuses as soon as the running total crosses it, before the rest is
/// decoded.
///
/// # Errors
///
/// - [`DecodeError::Unsupported`] when the bytes cannot become audio.
/// - [`DecodeError::TooLong`] when the decoded duration passes the cap.
/// - [`DecodeError::ResampleFailed`] when the resampler fails on audio that
///   decoded.
pub fn decode_and_resample(
    bytes: Vec<u8>,
    max_duration_seconds: f64,
) -> Result<DecodeOutcome, DecodeError> {
    let mut samples = Vec::new();
    let mut downsampler: Option<StreamingResampler> = None;
    // The stream's first-seen rate; any later change is refused, whichever
    // side of the engine's rate it crosses.
    let mut stream_rate = 0_u32;
    let (packets_consumed, peak_source_frames) =
        run_decoder(bytes, max_duration_seconds, |mono, rate| {
            if stream_rate == 0 {
                stream_rate = rate;
            }
            if rate != stream_rate {
                return Err(DecodeError::Unsupported {
                    detail: "the sample rate changed mid-stream".to_owned(),
                });
            }
            if stream_rate == ENGINE_RATE {
                samples.extend_from_slice(mono);
                return Ok(());
            }
            if downsampler.is_none() {
                downsampler = Some(StreamingResampler::new(stream_rate)?);
            }
            downsampler
                .as_mut()
                .expect("a resampler was just built for this rate")
                .push(mono, &mut samples)
        })?;
    if let Some(resampler) = downsampler.as_mut() {
        resampler.finish(&mut samples)?;
    }
    if samples.is_empty() {
        return Err(DecodeError::Unsupported {
            detail: "no audio decoded".to_owned(),
        });
    }
    Ok(DecodeOutcome {
        audio: DecodedAudio {
            samples,
            rate: ENGINE_RATE,
        },
        packets_consumed,
        peak_source_frames,
    })
}

/// Probe and decode the upload, handing every packet's mono frames to
/// `on_chunk` with the stream's rate, under the duration cap. Returns the
/// packets consumed and the peak source-rate frames held at once.
fn run_decoder(
    bytes: Vec<u8>,
    max_duration_seconds: f64,
    mut on_chunk: impl FnMut(&[f32], u32) -> Result<(), DecodeError>,
) -> Result<(usize, usize), DecodeError> {
    let mut bytes = bytes;
    repair_streamed_wav_sizes(&mut bytes);
    let probed = symphonia::default::get_probe().probe(
        &Hint::new(),
        MediaSourceStream::new(
            Box::new(Cursor::new(bytes)),
            MediaSourceStreamOptions::default(),
        ),
        FormatOptions::default(),
        MetadataOptions::default(),
    );
    let mut format = probed.map_err(undecodable)?;

    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| DecodeError::Unsupported {
            detail: "no audio track".to_owned(),
        })?;
    let params = match &track.codec_params {
        Some(CodecParameters::Audio(params)) => params,
        _ => {
            return Err(DecodeError::Unsupported {
                detail: "the audio track carries no audio codec parameters".to_owned(),
            });
        }
    };
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(params, &AudioDecoderOptions::default())
        .map_err(undecodable)?;
    let track_id = track.id;

    let mut interleaved: Vec<f32> = Vec::new();
    let mut duration_seconds = 0.0_f64;
    let mut rate = 0_u32;
    let mut packets_consumed = 0_usize;
    let mut decoded_any = false;
    let mut peak_source_frames = 0_usize;

    while let Some(packet) = format.next_packet().map_err(undecodable)? {
        if packet.track_id != track_id {
            continue;
        }
        packets_consumed += 1;
        let decoded = decoder.decode(&packet).map_err(undecodable)?;
        let spec = decoded.spec();
        let frames = decoded.frames();
        // A decoder may hand back nothing for a packet it only primed on.
        if frames == 0 {
            continue;
        }
        if rate == 0 {
            rate = spec.rate();
        }
        duration_seconds += frames as f64 / f64::from(rate);
        if duration_seconds > max_duration_seconds {
            return Err(DecodeError::TooLong {
                seconds: duration_seconds,
                limit_seconds: max_duration_seconds,
                packets_consumed,
            });
        }
        interleaved.clear();
        decoded.copy_to_vec_interleaved::<f32>(&mut interleaved);
        let channels = spec.channels().count();
        let mono = if channels <= 1 {
            &interleaved[..]
        } else {
            // Average the channels to mono, in place, frame by frame.
            for frame in 0..frames {
                let sum: f32 = interleaved[frame * channels..(frame + 1) * channels]
                    .iter()
                    .sum();
                interleaved[frame] = sum / channels as f32;
            }
            &interleaved[..frames]
        };
        decoded_any = true;
        peak_source_frames = peak_source_frames.max(mono.len());
        on_chunk(mono, rate)?;
    }

    if !decoded_any {
        return Err(DecodeError::Unsupported {
            detail: "no audio decoded".to_owned(),
        });
    }

    Ok((packets_consumed, peak_source_frames))
}

/// Repair a streamed WAV's sizes: when the `data` chunk declares the streaming
/// marker or more than the upload holds, it is set to what the upload holds,
/// and the RIFF size to the upload's length less its header.
fn repair_streamed_wav_sizes(bytes: &mut [u8]) {
    const STREAMING_MARKER: u32 = u32::MAX;
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return;
    }
    let mut pos = 12;
    while let Some(header) = bytes.get(pos..pos + 8) {
        let declared = u32::from_le_bytes(header[4..8].try_into().expect("four bytes"));
        let body = pos + 8;
        if &header[0..4] == b"data" {
            let remaining = u32::try_from(bytes.len() - body).unwrap_or(u32::MAX);
            if declared == STREAMING_MARKER || declared > remaining {
                bytes[pos + 4..pos + 8].copy_from_slice(&remaining.to_le_bytes());
                let riff_size = u32::try_from(bytes.len() - 8).unwrap_or(u32::MAX);
                bytes[4..8].copy_from_slice(&riff_size.to_le_bytes());
            }
            return;
        }
        // A chunk whose size leaves the file ends the walk; the reader decides the rest.
        let Some(next) = body
            .checked_add(declared as usize)
            .and_then(|end| end.checked_add(usize::try_from(declared & 1).expect("zero or one")))
        else {
            return;
        };
        if next > bytes.len() {
            return;
        }
        pos = next;
    }
}

/// Every symphonia failure is an upload this server cannot decode.
fn undecodable(failure: DecodeFailure) -> DecodeError {
    let detail = match failure {
        DecodeFailure::Unsupported(what) => format!("unsupported: {what}"),
        DecodeFailure::DecodeError(what) => format!("decode error: {what}"),
        DecodeFailure::LimitError(what) => format!("limit: {what}"),
        DecodeFailure::ResetRequired => "the stream's parameters changed mid-stream".to_owned(),
        DecodeFailure::IoError(error) => format!("read error: {error}"),
        DecodeFailure::SeekError(_) => "seek error".to_owned(),
        _ => "undecodable".to_owned(),
    };
    DecodeError::Unsupported { detail }
}
