//! Tests for the intake module's multipart reading and request-shape caps.

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, FromRequest, Multipart};
use axum::http::{
    header::{CONTENT_TYPE, RETRY_AFTER},
    Request, StatusCode,
};
use axum::response::IntoResponse;
use intake::{
    decode, decode_and_resample, intake, read_upload, resample, DecodedAudio, IntakeAdmission,
    IntakeError, IntakeLimits,
};

use colcheia_audio_server::intake;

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
    read_upload_request(parts, limits)
        .await
        .map(|(audio, _fields)| audio)
}

async fn read_upload_request(
    parts: &[Part<'_>],
    limits: &IntakeLimits,
) -> Result<(Vec<u8>, Vec<(String, String)>), IntakeError> {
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
    let audio = outcome.audio;
    assert_eq!(audio.rate, rate);
    assert_eq!(audio.samples.len(), frames);
}

#[test]
fn flac_decodes_to_its_streaminfo_frame_count_and_rate() {
    let bytes = fixture("librispeech.flac");
    let (rate, frames, channels) = flac_rate_frames_channels(&bytes);
    let audio = decode(bytes.clone(), &limits())
        .expect("flac decodes")
        .audio;
    assert_eq!(audio.rate, rate);
    assert_eq!(audio.samples.len(), frames);
    assert_eq!(channels, 1);
}

#[test]
fn overlong_audio_is_400() {
    let bytes = fixture("passage.wav");
    let full = decode(bytes.clone(), &limits()).expect("under the production cap");
    let mut five_seconds = limits();
    five_seconds.max_duration_seconds = 5.0;
    let error = decode(bytes, &five_seconds).expect_err("the cap refuses the upload");
    let IntakeError::TooLong {
        seconds,
        limit_seconds,
        packets_consumed,
    } = error
    else {
        panic!("{error:?}");
    };
    assert_eq!(
        IntakeError::TooLong {
            seconds,
            limit_seconds,
            packets_consumed
        }
        .status(),
        StatusCode::BAD_REQUEST
    );
    assert!(
        (5.0..=5.0 + 4096.0 / 24_000.0).contains(&seconds),
        "refused at {seconds} s"
    );
    assert_eq!(limit_seconds, 5.0);
    assert!(
        packets_consumed < full.packets_consumed,
        "{packets_consumed} packets against a full decode's {}",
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
        .audio;
    assert_eq!(audio.rate, 16_000);
    assert_eq!(audio.samples.len(), frames);
    assert!(
        audio.samples.iter().all(|s| s.abs() < 1e-3),
        "the average of +0.5 and -0.5 is 0"
    );
}

#[test]
fn decode_mpeg_matches_the_twin() {
    // The API's `mpeg` is an MPEG audio elementary stream, the same bytes as
    // `passage.mp3` under its other name.
    assert_decodes_like_the_twin("passage.mpeg");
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
        .audio;
    assert_eq!(decoded.rate, 24_000);
    let expected = (decoded.samples.len() as f64 * 16_000.0 / 24_000.0).ceil() as usize;
    let out = resample(decoded).expect("the passage resamples");
    assert_eq!(out.rate, 16_000);
    // The whole-clip convention, exactly: the ceiling of the input frames
    // times the ratio. The streaming site reaches it by flushing the
    // resampler's tail with zero chunks, as a whole-clip pass does.
    assert_eq!(
        out.samples.len(),
        expected,
        "output frames against the whole-clip convention"
    );
}

// ---- admission ----

#[tokio::test]
async fn admission_refuses_the_third_intake_with_retry_after() {
    let admission = IntakeAdmission::default();
    let _first = admission.try_acquire().expect("first slot");
    let _second = admission.try_acquire().expect("second slot");
    let error = admission.try_acquire().expect_err("both slots are held");
    assert!(matches!(error, IntakeError::CapacityExceeded), "{error:?}");
    assert_eq!(error.status(), StatusCode::TOO_MANY_REQUESTS);
    let response = error.into_response();
    assert_eq!(response.headers()[RETRY_AFTER], "1");
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the body is read");
    let envelope: serde_json::Value = serde_json::from_slice(&body).expect("a JSON envelope");
    assert_eq!(envelope["error"]["type"], "rate_limit_error", "{envelope}");
    assert_eq!(
        envelope["error"]["code"], "rate_limit_exceeded",
        "{envelope}"
    );
    assert_eq!(
        envelope["error"]["param"],
        serde_json::Value::Null,
        "{envelope}"
    );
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

// ---- the intake acceptance ----

/// The twin WAV's PCM payload read by hand: int16 little-endian after the
/// `data` chunk header, converted exactly as the engine's golden pipeline
/// reads it. This is the decode oracle: symphonia must produce these samples.
fn twin_pcm_payload() -> Vec<f32> {
    let bytes = fixture("passage.wav");
    let mut pos = 12;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = usize::try_from(u32::from_le_bytes(
            bytes[pos + 4..pos + 8].try_into().unwrap(),
        ))
        .unwrap();
        let body = pos + 8;
        if id == b"data" {
            let data_len =
                if size == usize::try_from(u32::MAX).unwrap() || body + size > bytes.len() {
                    bytes.len() - body
                } else {
                    size
                };
            return bytes[body..body + data_len]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| f32::from(i16::from_le_bytes(*pair)) / 32768.0)
                .collect();
        }
        pos = body + size + (size & 1);
    }
    panic!("the twin carries no data chunk");
}

/// An independent windowed-sinc resampler, written here so the test does not
/// trust the one it checks: a 256-tap Blackman-Harris sinc evaluated directly
/// at every output position, with the cutoff the module's resampler picks for
/// those parameters: rubato's documented approximation for the relative
/// cutoff of a sinc of `n` points, `1 / (1 + 13.7452/n + 121.7353/n^2 +
/// 5964.163/n^3)`, which for 256 points is 0.947 of the output Nyquist. Slow,
/// and exact: against an analytic sine it is within 2e-6 at zero shift.
fn sinc_resample_reference(input: &[f32], from_rate: u32, to_rate: u32, offset: f64) -> Vec<f32> {
    let step = f64::from(from_rate) / f64::from(to_rate);
    // The cutoff as a fraction of the input Nyquist: relative to the output
    // Nyquist, then scaled by the output-to-input rate ratio.
    let points = 256.0_f64;
    let relative = 1.0
        / (1.0
            + 13.7452 / points
            + 121.7353 / (points * points)
            + 5964.163 / (points * points * points));
    let cutoff = relative * f64::from(to_rate) / f64::from(from_rate);
    let taps = 128_i64;
    let out_len = (input.len() as f64 / step).floor() as usize;
    (0..out_len)
        .map(|out| {
            // Every output position moves by `offset` input samples: the fixed
            // delay the module's resampler carries against the input's time axis.
            let position = out as f64 * step + offset;
            let base = position.floor() as i64;
            let frac = position - base as f64;
            let (mut sum, mut norm) = (0.0_f64, 0.0_f64);
            for k in -taps..=taps {
                let index = base + k;
                if index < 0 || index >= input.len() as i64 {
                    continue;
                }
                // Distance from the output position, in input samples, scaled
                // by the cutoff: the low-pass the downsampler applies.
                let t = (k as f64 - frac).abs() * cutoff;
                let sinc = if t < 1e-9 {
                    1.0
                } else {
                    (std::f64::consts::PI * t).sin() / (std::f64::consts::PI * t)
                };
                let x = std::f64::consts::TAU * (k + taps) as f64 / (2.0 * taps as f64);
                let window = 0.35875 - 0.48829 * x.cos() + 0.14128 * (2.0 * x).cos()
                    - 0.01168 * (3.0 * x).cos();
                let weight = sinc * window;
                sum += f64::from(input[index as usize]) * weight;
                norm += weight;
            }
            (sum / norm) as f32
        })
        .collect()
}

/// The module's resampler against the reference, as (delay in output samples,
/// max absolute error, rms error).
///
/// The module's resampler trims its filter delay in whole frames, so a fixed
/// fraction of a sample remains between its output and the input's time axis.
/// The delay is estimated once, by scanning shifts and comparing against the
/// reference shifted with a cubic interpolant (good enough to locate a shift
/// of well under a sample); the reference is then re-evaluated at the shifted
/// positions themselves, and the residual is measured exactly against that.
fn residual_after_alignment(
    ours: &[f32],
    input: &[f32],
    from_rate: u32,
    to_rate: u32,
) -> (f32, f32, f64) {
    let reference = sinc_resample_reference(input, from_rate, to_rate, 0.0);
    let step = f64::from(from_rate) / f64::from(to_rate);
    let n = ours.len().min(reference.len());
    let (lo, hi) = (64_usize, n - 64);
    let interpolated = |position: f64| -> f32 {
        // Catmull-Rom through the four samples around the position.
        let base = position.floor() as i64;
        let t = (position - base as f64) as f32;
        let at = |k: i64| -> f32 {
            let index = base + k;
            if index < 0 || index >= reference.len() as i64 {
                0.0
            } else {
                reference[index as usize]
            }
        };
        let (p0, p1, p2, p3) = (at(-1), at(0), at(1), at(2));
        0.5 * ((2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t * t
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t * t * t)
    };
    let rms_under = |shift: f64| -> f64 {
        let mut sum = 0.0_f64;
        for (index, actual) in ours.iter().enumerate().take(hi).skip(lo) {
            let error = actual - interpolated(index as f64 + shift);
            sum += f64::from(error * error);
        }
        (sum / (hi - lo) as f64).sqrt()
    };
    let mut best = (0.0_f64, f64::MAX);
    for k in -20..=20 {
        let shift = f64::from(k) / 20.0;
        let rms = rms_under(shift);
        if rms < best.1 {
            best = (shift, rms);
        }
    }
    for k in -10..=10 {
        let shift = best.0 + f64::from(k) / 200.0;
        let rms = rms_under(shift);
        if rms < best.1 {
            best = (shift, rms);
        }
    }
    let aligned = sinc_resample_reference(input, from_rate, to_rate, best.0 * step);
    let (mut max, mut sum) = (0.0_f32, 0.0_f64);
    for i in lo..hi {
        let error = (ours[i] - aligned[i]).abs();
        max = max.max(error);
        sum += f64::from(error * error);
    }
    (best.0 as f32, max, (sum / (hi - lo) as f64).sqrt())
}

/// The largest sample error the two resamplers may show anywhere on the clip.
const MAX_ERROR: f32 = 3e-2;
/// The largest rms error over the clip.
const RMS_ERROR: f64 = 2e-3;

#[test]
fn decode_resamples_to_16k_mono() {
    // Decode: exact. The twin's payload, read by hand as the engine's golden
    // pipeline reads it, must come out of the decoder sample for sample.
    let audio = decode(fixture("passage.wav"), &limits())
        .expect("the twin decodes")
        .audio;
    assert_eq!(audio.rate, 24_000);
    assert_eq!(audio.samples, twin_pcm_payload());

    // The request path, on the same upload: resampled as it decodes. The whole
    // clip at its source rate is 517,015 frames; the request path must never
    // hold more than one packet or one resampler chunk at once.
    let outcome = decode_and_resample(fixture("passage.wav"), &limits())
        .expect("the twin resamples as it decodes");
    let resampled = outcome.audio;
    assert_eq!(resampled.rate, 16_000);
    eprintln!(
        "peak source-rate frames held: {}",
        outcome.peak_source_frames
    );
    assert!(
        outcome.peak_source_frames <= RESAMPLE_CHUNK_FRAMES_BOUND,
        "{} source-rate frames held at once",
        outcome.peak_source_frames
    );

    // Within the passband tolerance two windowed-sinc downsamplers have for
    // each other. Both are low-pass filters with a transition band around
    // 7.6 kHz (0.947 of the output Nyquist); they may differ in that band and
    // at the clip's edges, nowhere else. The reference is evaluated directly
    // at every output position with the same cutoff; the module's resampler
    // keeps a fixed fraction of a sample of delay against the input's time
    // axis because it trims its filter delay in whole frames. The test
    // estimates that delay once (bounded to one sample), re-evaluates the
    // reference at the shifted positions, and bounds the residual: max 0.0185
    // and rms 0.00096 measured on a whole-clip pass, bounded at 0.03 and 0.002.
    let (shift, max, rms) =
        residual_after_alignment(&resampled.samples, &twin_pcm_payload(), 24_000, 16_000);
    eprintln!(
        "resample against the reference: delay {shift:+.3} samples, max {max:.5}, rms {rms:.7}"
    );
    assert!(shift.abs() <= 1.0, "delay {shift} samples");
    assert!(max <= MAX_ERROR, "max error {max}");
    assert!(rms <= RMS_ERROR, "rms error {rms}");
}

/// The most source-rate audio the request path may hold at once: the
/// resampler's input chunk, plus one decoder packet. The WAV reader yields
/// packets of a few thousand frames; a whole-clip implementation would report
/// the clip's 517,015.
const RESAMPLE_CHUNK_FRAMES_BOUND: usize = 8192;

#[test]
fn duration_guard_fires_during_decode() {
    let bytes = fixture("passage.mp3");
    let full = decode(bytes.clone(), &limits()).expect("under the production cap");
    let mut ten_seconds = limits();
    ten_seconds.max_duration_seconds = 10.0;
    let error =
        decode(bytes, &ten_seconds).expect_err("the lossy fixture passes the ten-second cap");
    let IntakeError::TooLong {
        seconds,
        packets_consumed,
        ..
    } = error
    else {
        panic!("{error:?}");
    };
    assert!(
        seconds > 10.0 && seconds <= 10.0 + 1152.0 / 24_000.0,
        "refused at {seconds} s"
    );
    assert!(
        packets_consumed < full.packets_consumed,
        "{packets_consumed} packets against a full decode's {}",
        full.packets_consumed
    );
}

/// One decode test per accepted container: same rate as the twin, length
/// within one codec frame plus encoder delay, and a lag-searched correlation
/// against the twin over a one-second slice.
fn assert_decodes_like_the_twin(name: &str) {
    let twin = decode(fixture("passage.wav"), &limits())
        .expect("the twin decodes")
        .audio;
    let audio = decode(fixture(name), &limits())
        .unwrap_or_else(|error| panic!("{name}: {error:?}"))
        .audio;
    assert_eq!(audio.rate, twin.rate, "{name}");
    assert!(
        audio.samples.len().abs_diff(twin.samples.len()) <= 2400,
        "{name}: {} frames against the twin's {}",
        audio.samples.len(),
        twin.samples.len()
    );
    let r = best_correlation(
        &twin.samples,
        &audio.samples,
        5 * twin.rate as usize,
        twin.rate as usize,
        2400 / 32 * 32,
    );
    eprintln!("{name}: correlation {r:.4}");
    assert!(r >= 0.9, "{name}: correlation {r}");
}

#[test]
fn decode_mp3_matches_the_twin() {
    assert_decodes_like_the_twin("passage.mp3");
}

#[test]
fn decode_mpga_matches_the_twin() {
    assert_decodes_like_the_twin("passage.mpga");
}

#[test]
fn decode_m4a_matches_the_twin() {
    assert_decodes_like_the_twin("passage.m4a");
}

#[test]
fn decode_mp4_matches_the_twin() {
    assert_decodes_like_the_twin("passage.mp4");
}

#[test]
fn decode_ogg_matches_the_twin() {
    assert_decodes_like_the_twin("passage.ogg");
}

#[test]
fn decode_webm_matches_the_twin() {
    assert_decodes_like_the_twin("passage.webm");
}

#[tokio::test]
async fn intake_concurrency_is_bounded() {
    let admission = IntakeAdmission::default();
    let _first = admission.try_acquire().expect("first slot");
    let _second = admission.try_acquire().expect("second slot");

    // A body that is not multipart at all: had the handler read it before
    // taking a slot, the error would be MalformedMultipart (400). The 429
    // proves the admission comes first and the body stays unread.
    let request = Request::builder()
        .header(
            CONTENT_TYPE,
            format!("multipart/form-data; boundary={BOUNDARY}"),
        )
        .body(Body::from("not a multipart body at all"))
        .expect("the test request is well formed");
    let multipart = Multipart::from_request(request, &())
        .await
        .expect("a multipart body");
    let error = intake(multipart, &admission, &limits())
        .await
        .expect_err("every slot is in use");
    assert!(matches!(error, IntakeError::CapacityExceeded), "{error:?}");
    assert_eq!(error.status(), StatusCode::TOO_MANY_REQUESTS);
    let response = error.into_response();
    assert_eq!(response.headers()[RETRY_AFTER], "1");
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the body is read");
    let envelope: serde_json::Value = serde_json::from_slice(&body).expect("a JSON envelope");
    assert_eq!(envelope["error"]["type"], "rate_limit_error", "{envelope}");
    assert_eq!(
        envelope["error"]["code"], "rate_limit_exceeded",
        "{envelope}"
    );
    assert_eq!(
        envelope["error"]["param"],
        serde_json::Value::Null,
        "{envelope}"
    );

    // A slot released by a finished request admits the next one, which then
    // reads its body through to 16 kHz mono.
    drop(_first);
    let upload = fixture("passage.wav");
    let parts = [file_part(&upload)];
    let mut request = Request::builder()
        .header(
            CONTENT_TYPE,
            format!("multipart/form-data; boundary={BOUNDARY}"),
        )
        .body(Body::from(multipart_body(&parts)))
        .expect("the test request is well formed");
    DefaultBodyLimit::disable().apply(&mut request);
    let multipart = Multipart::from_request(request, &())
        .await
        .expect("a multipart body");
    let (audio, _fields, _bytes, _permit) = intake(multipart, &admission, &limits())
        .await
        .expect("a released slot admits");
    assert_eq!(audio.rate, 16_000);
    assert!(!audio.samples.is_empty());
}

#[tokio::test]
async fn slow_intake_is_408() {
    // An intake deadline of zero: the intake's first await outlives it, the
    // slot goes back, and the client is told the request took too long.
    let admission = IntakeAdmission::default();
    let mut no_time = limits();
    no_time.max_intake_seconds = 0.0;
    let upload = fixture("passage.mp3");
    let parts = [file_part(&upload)];
    let mut request = Request::builder()
        .header(
            CONTENT_TYPE,
            format!("multipart/form-data; boundary={BOUNDARY}"),
        )
        .body(Body::from(multipart_body(&parts)))
        .expect("the test request is well formed");
    DefaultBodyLimit::disable().apply(&mut request);
    let multipart = Multipart::from_request(request, &())
        .await
        .expect("a multipart body");
    let error = intake(multipart, &admission, &no_time)
        .await
        .expect_err("no intake finishes in no time");
    assert!(matches!(error, IntakeError::TooSlow { .. }), "{error:?}");
    assert_eq!(error.status(), StatusCode::REQUEST_TIMEOUT);
    let response = error.into_response();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the body is read");
    let envelope: serde_json::Value = serde_json::from_slice(&body).expect("a JSON envelope");
    assert_eq!(
        envelope["error"]["type"], "invalid_request_error",
        "{envelope}"
    );
    assert_eq!(envelope["error"]["param"], "file", "{envelope}");
    assert_eq!(
        envelope["error"]["code"],
        serde_json::Value::Null,
        "{envelope}"
    );
    // The slot went back with the refusal.
    assert!(
        admission.try_acquire().is_ok(),
        "the slow intake kept its slot"
    );
}

#[tokio::test]
async fn request_without_a_file_is_400() {
    let error = read(&[field("model", b"tiny")], &limits())
        .await
        .expect_err("no file field");
    assert!(matches!(error, IntakeError::MissingFile), "{error:?}");
    assert_eq!(error.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn no_temporary_file_is_written() {
    const CHILD_MODE: &str = "COLCHEIA_INTAKE_NO_TEMP_CHILD";

    if std::env::var_os(CHILD_MODE).is_some() {
        let upload = fixture("passage.mp3");
        let parts = [file_part(&upload)];
        let bytes = read(&parts, &limits()).await.expect("the upload is read");
        let audio = decode(bytes, &limits()).expect("decodes").audio;
        let _ = resample(audio).expect("resamples");
        return;
    }

    let shared_temp_dir = std::env::temp_dir();
    let private_temp_dir = (0_u32..)
        .find_map(|attempt| {
            let path = shared_temp_dir.join(format!(
                "colcheia-intake-no-temp-{}-{attempt}",
                std::process::id()
            ));
            match std::fs::create_dir(&path) {
                Ok(()) => Some(path),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => None,
                Err(error) => panic!("create private temp directory: {error}"),
            }
        })
        .expect("a private temp directory is available");

    #[cfg(unix)]
    std::fs::set_permissions(
        &private_temp_dir,
        std::os::unix::fs::PermissionsExt::from_mode(0o700),
    )
    .expect("make the temp directory private");

    let status = std::process::Command::new(
        std::env::current_exe().expect("the intake test executable is available"),
    )
    .args(["--exact", "no_temporary_file_is_written", "--nocapture"])
    .env(CHILD_MODE, "1")
    .env("TMPDIR", &private_temp_dir)
    .status()
    .expect("run the intake test in a child process");
    assert!(status.success(), "the child intake failed: {status}");

    let entries = std::fs::read_dir(&private_temp_dir).expect("read the private temp directory");
    assert!(
        entries.into_iter().next().is_none(),
        "the intake wrote a temporary file"
    );
    std::fs::remove_dir(&private_temp_dir).expect("remove the private temp directory");
}
