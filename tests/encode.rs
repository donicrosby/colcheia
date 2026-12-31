use colcheia_executor::TranscribedSegment;

#[path = "../src/server/encode.rs"]
mod encode;

use encode::{json_body, srt_body, text_body, verbose_json_body, vtt_body};

fn segments() -> Vec<TranscribedSegment> {
    vec![
        TranscribedSegment {
            start: 1.2349,
            end: 2.3459,
            text: "Hello".into(),
        },
        TranscribedSegment {
            start: 3.0,
            end: 4.0,
            text: " world!".into(),
        },
    ]
}

#[test]
fn json_text_verbose_shapes() {
    let segments = segments();

    let json: serde_json::Value =
        serde_json::from_str(&json_body(&segments).expect("JSON encodes")).expect("JSON parses");
    assert_eq!(json, serde_json::json!({"text": "Hello world!"}));
    assert_eq!(text_body(&segments), "Hello world!");

    let verbose: serde_json::Value =
        serde_json::from_str(&verbose_json_body(&segments, 4.5).expect("verbose JSON encodes"))
            .expect("verbose JSON parses");
    assert_eq!(
        verbose,
        serde_json::json!({
            "task": "transcribe",
            "language": "english",
            "duration": 4.5,
            "text": "Hello world!",
            "segments": [
                {"id": 0, "start": 1.2349, "end": 2.3459, "text": "Hello", "temperature": 0.0},
                {"id": 1, "start": 3.0, "end": 4.0, "text": " world!", "temperature": 0.0}
            ]
        })
    );
    let verbose_segments = verbose["segments"].as_array().expect("segment array");
    for segment in verbose_segments {
        for absent in [
            "seek",
            "tokens",
            "avg_logprob",
            "compression_ratio",
            "no_speech_prob",
        ] {
            assert!(segment.get(absent).is_none(), "{absent} must be absent");
        }
    }
}

#[test]
fn srt_matches_subrip_convention() {
    assert_eq!(
        srt_body(&segments()),
        "1\n00:00:01,234 --> 00:00:02,345\nHello\n\n2\n00:00:03,000 --> 00:00:04,000\n world!\n\n"
    );
}

#[test]
fn vtt_matches_webvtt_convention() {
    assert_eq!(
        vtt_body(&segments()),
        "WEBVTT\n\n1\n00:00:01.234 --> 00:00:02.345\nHello\n\n2\n00:00:03.000 --> 00:00:04.000\n world!\n\n"
    );
}
