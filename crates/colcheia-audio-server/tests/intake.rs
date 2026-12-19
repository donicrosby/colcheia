//! Tests for the intake module's multipart reading and request-shape caps.

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, FromRequest, Multipart};
use axum::http::{
    Request, StatusCode,
    header::{CONTENT_TYPE, RETRY_AFTER},
};
use axum::response::IntoResponse;
use intake::{
    DecodedAudio, IntakeAdmission, IntakeError, IntakeLimits, decode, read_upload, resample,
};

#[path = "../src/intake.rs"]
mod intake;

const BOUNDARY: &str = "colcheia-intake-test-boundary";

struct Part<'a> {
    name: &'a str,
    file_name: Option<&'a str>,
    content: &'a [u8],
}

fn field<'a>(name: &'a str, content: &'a [u8]) -> Part<'a> {
    Part {
        name,
        file_name: None,
        content,
    }
}

fn file_part<'a>(content: &'a [u8]) -> Part<'a> {
    Part {
        name: "file",
        file_name: Some("audio.wav"),
        content,
    }
}

fn multipart_body(parts: &[Part<'_>]) -> Vec<u8> {
    let mut body = Vec::new();
    for part in parts {
        body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
        match part.file_name {
            Some(file_name) => body.extend_from_slice(
                format!(
                    "Content-Disposition: form-data; name=\"{}\"; filename=\"{file_name}\"\r\n\
                     Content-Type: application/octet-stream\r\n\r\n",
                    part.name
                )
                .as_bytes(),
            ),
            None => body.extend_from_slice(
                format!(
                    "Content-Disposition: form-data; name=\"{}\"\r\n\r\n",
                    part.name
                )
                .as_bytes(),
            ),
        }
        body.extend_from_slice(part.content);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    body
}

async fn read(parts: &[Part<'_>], limits: &IntakeLimits) -> Result<Vec<u8>, IntakeError> {
    let mut request = Request::builder()
        .header(
            CONTENT_TYPE,
            format!("multipart/form-data; boundary={BOUNDARY}"),
        )
        .body(Body::from(multipart_body(parts)))
        .expect("the test request is well formed");
    // The module enforces the body cap itself; the test request carries no
    // wire-level limit of its own.
    DefaultBodyLimit::disable().apply(&mut request);
    let multipart = Multipart::from_request(request, &())
        .await
        .expect("the test body is a well-formed multipart body");
    read_upload(multipart, limits).await
}

async fn assert_refusal(
    error: IntakeError,
    expected_status: StatusCode,
    expected_code: Option<&str>,
    expected_param: Option<&str>,
) {
    let response = error.into_response();
    assert_eq!(response.status(), expected_status);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the envelope body is readable");
    let envelope: serde_json::Value =
        serde_json::from_slice(&body).expect("the envelope body is JSON");
    assert_eq!(envelope["error"]["type"], "invalid_request_error");
    assert!(
        envelope["error"]["message"].is_string(),
        "the envelope carries a message"
    );
    match expected_code {
        Some(code) => assert_eq!(envelope["error"]["code"], code),
        None => assert!(
            envelope["error"]["code"].is_null(),
            "the design names no code for this refusal"
        ),
    }
    match expected_param {
        Some(param) => assert_eq!(envelope["error"]["param"], param),
        None => assert!(
            envelope["error"]["param"].is_null(),
            "the refusal names no parameter"
        ),
    }
}

#[tokio::test]
async fn oversize_upload_is_413() {
    let content = vec![0u8; IntakeLimits::DEFAULT_MAX_BODY_BYTES + 1];
    let error = read(&[file_part(&content)], &IntakeLimits::default())
        .await
        .expect_err("a body past the cap is refused");
    assert_refusal(
        error,
        StatusCode::PAYLOAD_TOO_LARGE,
        Some("payload_too_large"),
        Some("file"),
    )
    .await;
}

#[tokio::test]
async fn field_caps_are_400() {
    let limits = IntakeLimits::default();
    let audio = b"RIFF\x00\x00\x00\x00WAVEfmt ".as_slice();

    let error = read(&[field("language", b"en")], &limits)
        .await
        .expect_err("a request without a file part is refused");
    assert_refusal(error, StatusCode::BAD_REQUEST, None, Some("file")).await;

    let error = read(&[file_part(audio), file_part(audio)], &limits)
        .await
        .expect_err("a request with two file parts is refused");
    assert_refusal(error, StatusCode::BAD_REQUEST, None, Some("file")).await;

    let names: Vec<String> = (0..=IntakeLimits::DEFAULT_MAX_NON_FILE_FIELDS)
        .map(|index| format!("field-{index}"))
        .collect();
    let mut parts: Vec<Part<'_>> = names.iter().map(|name| field(name, b"x")).collect();
    parts.push(file_part(audio));
    let error = read(&parts, &limits)
        .await
        .expect_err("a request past the field-count cap is refused");
    assert_refusal(error, StatusCode::BAD_REQUEST, None, Some("field-32")).await;

    let long = vec![b'x'; IntakeLimits::DEFAULT_MAX_FIELD_BYTES + 1];
    let error = read(&[field("prompt", &long), file_part(audio)], &limits)
        .await
        .expect_err("a field past the field-size cap is refused");
    assert_refusal(error, StatusCode::BAD_REQUEST, None, Some("prompt")).await;
}

// ---- decode ----

/// The production limits, as a request gets them.
fn limits() -> IntakeLimits {
    IntakeLimits::default()
}

/// A fixture's bytes, by name.
fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("tests/fixtures/{name}"))
        .unwrap_or_else(|error| panic!("{name}: {error}"))
}

/// A PCM WAV: `rate` Hz, `channels` channels, 16-bit samples interleaved.
fn wav_bytes(rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
    let data_len = samples.len() * 2;
    let byte_rate = rate * u32::from(channels) * 2;
    let mut bytes = Vec::with_capacity(44 + data_len);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&u32::try_from(36 + data_len).unwrap().to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&channels.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&byte_rate.to_le_bytes());
    bytes.extend_from_slice(
        &u16::try_from(u32::from(channels) * 2)
            .unwrap()
            .to_le_bytes(),
    );
    bytes.extend_from_slice(&16_u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&u32::try_from(data_len).unwrap().to_le_bytes());
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    bytes
}

/// A WAV's sample rate and frame count, read from its own RIFF header.
fn riff_rate_and_frames(bytes: &[u8]) -> (u32, usize) {
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    let mut rate = 0;
    let mut channels = 0;
    let mut bits = 0;
    let mut frames = 0;
    let mut pos = 12;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = usize::try_from(u32::from_le_bytes(
            bytes[pos + 4..pos + 8].try_into().unwrap(),
        ))
        .unwrap();
        let body = pos + 8;
        if id == b"fmt " {
            channels = usize::from(u16::from_le_bytes(
                bytes[body + 2..body + 4].try_into().unwrap(),
            ));
            rate = u32::from_le_bytes(bytes[body + 4..body + 8].try_into().unwrap());
            bits = usize::from(u16::from_le_bytes(
                bytes[body + 14..body + 16].try_into().unwrap(),
            ));
        } else if id == b"data" {
            // A streamed WAV declares the streaming marker; its frames run to the file's end.
            let data_len =
                if size == usize::try_from(u32::MAX).unwrap() || body + size > bytes.len() {
                    bytes.len() - body
                } else {
                    size
                };
            frames = data_len / (channels * bits / 8);
        }
        pos = body + size + (size & 1);
    }
    (rate, frames)
}

/// A FLAC's sample rate, frame count and channel count, read from its own
/// STREAMINFO block.
fn flac_rate_frames_channels(bytes: &[u8]) -> (u32, usize, usize) {
    assert_eq!(&bytes[0..4], b"fLaC");
    assert_eq!(bytes[4] & 0x7f, 0, "the first block is STREAMINFO");
    let packed = u64::from_be_bytes(bytes[18..26].try_into().unwrap());
    let rate = u32::try_from(packed >> 44).unwrap();
    let channels = usize::try_from((packed >> 41) & 0x7).unwrap() + 1;
    let frames = usize::try_from(packed & ((1_u64 << 36) - 1)).unwrap();
    (rate, frames, channels)
}

/// Pearson's r between two slices.
fn correlation(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len());
    let n = x.len() as f32;
    let (mx, my) = (x.iter().sum::<f32>() / n, y.iter().sum::<f32>() / n);
    let mut sxy = 0.0;
    let mut sxx = 0.0;
    let mut syy = 0.0;
    for i in 0..x.len() {
        let (dx, dy) = (x[i] - mx, y[i] - my);
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
    }
    sxy / (sxx * syy).sqrt()
}

/// The best correlation of `candidate` against `reference[start..start + len]`
/// over encoder delays and paddings of up to `reach` samples, found coarse
/// (steps of 32) then fine.
fn best_correlation(
    reference: &[f32],
    candidate: &[f32],
    start: usize,
    len: usize,
    reach: usize,
) -> f32 {
    let x = &reference[start..start + len];
    let mut best = f32::MIN;
    let mut best_lag = 0_isize;
    for lag in -(reach as isize)..=(reach as isize) {
        let lag = lag * 32;
        let Some(y) = slice_at(candidate, start, lag, len) else {
            continue;
        };
        let r = correlation(x, y);
        if r > best {
            best = r;
            best_lag = lag;
        }
    }
    for lag in (best_lag - 32)..=(best_lag + 32) {
        let Some(y) = slice_at(candidate, start, lag, len) else {
            continue;
        };
        best = best.max(correlation(x, y));
    }
    best
}

/// `samples[start + lag..start + lag + len]`, or `None` when it leaves the slice.
fn slice_at(samples: &[f32], start: usize, lag: isize, len: usize) -> Option<&[f32]> {
    let from = isize::try_from(start).unwrap() + lag;
    if from < 0 {
        return None;
    }
    let from = usize::try_from(from).unwrap();
    samples.get(from..from.checked_add(len)?)
}

#[test]
fn unsupported_codec_is_415() {
    let error = decode(fixture("passage.opus"), &limits()).expect_err("opus is refused");
    assert!(
        matches!(error, intake::IntakeError::Unsupported { .. }),
        "{error:?}"
    );
    assert_eq!(error.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
}

#[test]
fn undecodable_audio_is_415() {
    let mut wav_shaped = b"RIFF".to_vec();
    wav_shaped.extend_from_slice(&[0; 200]);
    wav_shaped[8..12].copy_from_slice(b"WAVE");
    for bytes in [wav_shaped, b"not audio at all".to_vec()] {
        let error = decode(bytes, &limits()).expect_err("bytes that are not audio are refused");
        assert!(
            matches!(error, intake::IntakeError::Unsupported { .. }),
            "{error:?}"
        );
        assert_eq!(error.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
    }
}

#[test]
fn decode_passage_wav_matches_its_riff_header() {
    let bytes = fixture("passage.wav");
    let (rate, frames) = riff_rate_and_frames(&bytes);
    let outcome = decode(bytes.clone(), &limits()).expect("the twin decodes");
    let audio = outcome.audio.expect("under the cap");
    assert_eq!(audio.rate, rate);
    assert_eq!(audio.samples.len(), frames);
    assert!(outcome.refusal.is_none());
}

#[test]
fn lossy_fixtures_match_the_twin_within_one_frame_and_correlate() {
    let twin = decode(fixture("passage.wav"), &limits())
        .expect("the twin decodes")
        .audio
        .expect("audio");
    let one_second = twin.rate as usize;
    let start = 5 * twin.rate as usize;
    for name in [
        "passage.mp3",
        "passage.mpga",
        "passage.m4a",
        "passage.mp4",
        "passage.ogg",
        "passage.webm",
    ] {
        let audio = decode(fixture(name), &limits())
            .unwrap_or_else(|error| panic!("{name}: {error:?}"))
            .audio
            .expect("audio");
        assert_eq!(audio.rate, twin.rate, "{name}");
        // One codec frame (at most 1152 samples at this rate) plus encoder delay and padding.
        assert!(
            audio.samples.len().abs_diff(twin.samples.len()) <= 2400,
            "{name}: {} frames against the twin's {}",
            audio.samples.len(),
            twin.samples.len()
        );
        let r = best_correlation(
            &twin.samples,
            &audio.samples,
            start,
            one_second,
            2400 / 32 * 32,
        );
        eprintln!(
            "{name}: {} frames against the twin's {}, correlation {r:.4}",
            audio.samples.len(),
            twin.samples.len()
        );
        assert!(r >= 0.9, "{name}: correlation {r}");
    }
}

#[test]
fn flac_decodes_to_its_streaminfo_frame_count_and_rate() {
    let bytes = fixture("librispeech.flac");
    let (rate, frames, channels) = flac_rate_frames_channels(&bytes);
    let audio = decode(bytes.clone(), &limits())
        .expect("flac decodes")
        .audio
        .expect("audio");
    assert_eq!(audio.rate, rate);
    assert_eq!(audio.samples.len(), frames);
    assert_eq!(channels, 1);
}

#[test]
fn overlong_audio_is_400_mid_decode() {
    let bytes = fixture("passage.wav");
    let full = decode(bytes.clone(), &limits()).expect("under the production cap");
    assert!(full.refusal.is_none());
    let mut five_seconds = limits();
    five_seconds.max_duration_seconds = 5.0;
    let outcome =
        decode(bytes.clone(), &five_seconds).expect("the refusal is an outcome, not an error");
    let refusal = outcome.refusal.expect("refused");
    assert!(matches!(refusal, intake::IntakeError::TooLong { .. }));
    assert_eq!(refusal.status(), StatusCode::BAD_REQUEST);
    assert!(outcome.audio.is_none());
    assert!(
        outcome.packets_consumed < full.packets_consumed,
        "{} packets against a full decode's {}",
        outcome.packets_consumed,
        full.packets_consumed
    );
}

#[test]
fn stereo_decodes_to_the_channel_average() {
    let frames = 480;
    let mut samples = Vec::with_capacity(frames * 2);
    for _ in 0..frames {
        samples.push(16_384); // left at +0.5
        samples.push(-16_384); // right at -0.5
    }
    let bytes = wav_bytes(16_000, 2, &samples);
    let audio = decode(bytes.clone(), &limits())
        .expect("stereo decodes")
        .audio
        .expect("audio");
    assert_eq!(audio.rate, 16_000);
    assert_eq!(audio.samples.len(), frames);
    assert!(
        audio.samples.iter().all(|s| s.abs() < 1e-3),
        "the average of +0.5 and -0.5 is 0"
    );
}

#[test]
fn mpeg_program_stream_with_mp3_audio_is_415() {
    // The pinned symphonia refuses MP3 inside an MPEG program stream: its
    // demuxer hands the MPA decoder a signal spec the decoder rejects. The
    // upload is answered 415 like every other undecodable one, until the
    // decoder carries it.
    let error =
        decode(fixture("passage.mpeg"), &limits()).expect_err("refused by the pinned decoder");
    assert!(
        matches!(error, IntakeError::Unsupported { .. }),
        "{error:?}"
    );
    assert_eq!(error.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
}

// ---- resample ----

#[test]
fn sixteen_kilohertz_audio_passes_through_unchanged() {
    let audio = DecodedAudio {
        samples: vec![0.1, -0.2, 0.3],
        rate: 16_000,
    };
    let out = resample(audio).expect("already at the engine rate");
    assert_eq!(out.rate, 16_000);
    assert_eq!(out.samples, vec![0.1, -0.2, 0.3]);
}

#[test]
fn resampled_sine_keeps_its_pitch() {
    let rate = 48_000_u32;
    let samples = (0..rate)
        .map(|frame| (std::f32::consts::TAU * 440.0 * frame as f32 / rate as f32).sin())
        .collect();
    let out = resample(DecodedAudio { samples, rate }).expect("the sine resamples");
    let out = out.samples;
    assert!(
        out.len().abs_diff(rate as usize / 3) <= 1,
        "{} output frames for {} input frames",
        out.len(),
        rate
    );
    let positive_crossings = out
        .windows(2)
        .filter(|pair| pair[0] <= 0.0 && pair[1] > 0.0)
        .count();
    assert!(
        positive_crossings.abs_diff(440) <= 1,
        "{positive_crossings} positive zero crossings in one second"
    );
}

#[test]
fn resampled_passage_keeps_its_duration() {
    let decoded = decode(fixture("passage.wav"), &limits())
        .expect("the twin decodes")
        .audio
        .expect("audio");
    assert_eq!(decoded.rate, 24_000);
    let expected = decoded.samples.len() as f64 * 16_000.0 / 24_000.0;
    let out = resample(decoded).expect("the passage resamples");
    assert_eq!(out.rate, 16_000);
    assert!(
        (out.samples.len() as f64 - expected).abs() <= 1.0,
        "{} output frames for {expected} expected",
        out.samples.len()
    );
}

// ---- admission ----

#[test]
fn admission_refuses_the_third_intake_with_retry_after() {
    let admission = IntakeAdmission::default();
    let _first = admission.try_acquire().expect("first slot");
    let _second = admission.try_acquire().expect("second slot");
    let error = admission.try_acquire().expect_err("both slots are held");
    assert!(matches!(error, IntakeError::CapacityExceeded), "{error:?}");
    assert_eq!(error.status(), StatusCode::TOO_MANY_REQUESTS);
    let response = error.into_response();
    assert_eq!(response.headers()[RETRY_AFTER], "1");
}

#[test]
fn admission_returns_a_slot_when_the_request_ends() {
    let admission = IntakeAdmission::default();
    let first = admission.try_acquire().expect("first slot");
    let _second = admission.try_acquire().expect("second slot");
    assert!(admission.try_acquire().is_err(), "both slots are held");
    drop(first);
    assert!(
        admission.try_acquire().is_ok(),
        "a released slot admits again"
    );
}
