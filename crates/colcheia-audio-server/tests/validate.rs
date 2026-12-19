use axum::body::to_bytes;
use axum::response::IntoResponse;
use colcheia_audio_server::validate::{validate_request, ApiError, ResponseFormat};
use serde_json::Value;

fn fields(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
        .collect()
}

async fn error_json(error: ApiError) -> (axum::http::StatusCode, Value) {
    let response = error.into_response();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("serialized error body");
    (
        status,
        serde_json::from_slice(&bytes).expect("valid error JSON"),
    )
}

#[tokio::test]
async fn unsupported_field_is_400() {
    let rejected = [
        ("language", "fr"),
        ("temperature", "0.5"),
        ("response_format", "diarized_json"),
        ("response_format", "xml"),
        ("timestamp_granularities[]", "word"),
        ("timestamp_granularities[]", "segment"),
        ("prompt", "condition this request"),
        ("keywords", "Coltrane"),
        ("languages", "en"),
        ("include[]", "logprobs"),
        ("chunking_strategy", "auto"),
        ("known_speaker_names[]", "speaker"),
        ("known_speaker_references[]", "reference"),
        ("diarization", "true"),
    ];

    for (field, value) in rejected {
        let mut request_fields = fields(&[("model", "whisper-1")]);
        request_fields.push((field.to_owned(), value.to_owned()));
        let error = validate_request(&request_fields).expect_err("unsupported values are rejected");
        let (status, body) = error_json(error).await;
        assert_eq!(
            status,
            axum::http::StatusCode::BAD_REQUEST,
            "{field}={value}"
        );
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["param"], field);
        assert!(body["error"]["message"].is_string());
        assert!(body["error"]["code"].is_null());
    }
}

#[tokio::test]
async fn unknown_model_is_404() {
    let error = validate_request(&fields(&[("model", "../../checkpoint")]))
        .expect_err("model ids outside the served list are rejected");
    let (status, body) = error_json(error).await;
    assert_eq!(status, axum::http::StatusCode::NOT_FOUND);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["param"], "model");
    assert_eq!(body["error"]["code"], "model_not_found");
    assert!(body["error"]["message"].is_string());
}

#[tokio::test]
async fn internal_error_uses_fixed_message() {
    let (status, body) = error_json(ApiError::internal()).await;
    assert_eq!(status, axum::http::StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(
        body["error"]["message"],
        "The server had an error while processing your request"
    );
    assert_eq!(body["error"]["type"], "server_error");
    assert!(body["error"]["param"].is_null());
    assert!(body["error"]["code"].is_null());
}

#[tokio::test]
async fn missing_model_is_400() {
    let error =
        validate_request(&fields(&[("language", "en")])).expect_err("the model field is required");
    let (status, body) = error_json(error).await;
    assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["param"], "model");
}

#[tokio::test]
async fn allowed_fields_and_types_are_accepted() {
    // Each row: the form, and the options validation must select for it. The
    // omitted arm selects the defaults; the set arm selects what it sets, and
    // every accepted response format is witnessed through its own parse arm.
    for (request_fields, expected_format, expected_stream) in [
        (
            fields(&[("model", "whisper-1")]),
            ResponseFormat::Json,
            false,
        ),
        (
            fields(&[("model", "whisper-1"), ("response_format", "json")]),
            ResponseFormat::Json,
            false,
        ),
        (
            fields(&[("model", "whisper-1"), ("temperature", "0")]),
            ResponseFormat::Json,
            false,
        ),
        (
            fields(&[("model", "whisper-1"), ("stream", "false")]),
            ResponseFormat::Json,
            false,
        ),
        (
            fields(&[("model", "whisper-1"), ("language", "en")]),
            ResponseFormat::Json,
            false,
        ),
        (
            fields(&[("model", "whisper-1"), ("response_format", "text")]),
            ResponseFormat::Text,
            false,
        ),
        (
            fields(&[("model", "whisper-1"), ("response_format", "verbose_json")]),
            ResponseFormat::VerboseJson,
            false,
        ),
        (
            fields(&[("model", "whisper-1"), ("response_format", "srt")]),
            ResponseFormat::Srt,
            false,
        ),
        (
            fields(&[("model", "whisper-1"), ("response_format", "vtt")]),
            ResponseFormat::Vtt,
            false,
        ),
        (
            fields(&[
                ("model", "whisper-1"),
                ("response_format", "text"),
                ("temperature", "0"),
                ("stream", "false"),
                ("language", "en"),
            ]),
            ResponseFormat::Text,
            false,
        ),
    ] {
        let options = validate_request(&request_fields)
            .unwrap_or_else(|error| panic!("{error:?} for {request_fields:?}"));
        assert_eq!(
            options.response_format, expected_format,
            "{request_fields:?}"
        );
        assert_eq!(options.stream, expected_stream, "{request_fields:?}");
        assert_eq!(options.model, "whisper-1", "{request_fields:?}");
    }
}

#[tokio::test]
async fn invalid_types_are_400() {
    for request_fields in [
        fields(&[("model", "whisper-1"), ("temperature", "hot")]),
        fields(&[("model", "whisper-1"), ("stream", "1")]),
        fields(&[("model", "whisper-1"), ("language", "fr")]),
        fields(&[("model", "whisper-1"), ("response_format", "diarized_json")]),
        fields(&[
            ("model", "whisper-1"),
            ("timestamp_granularities[]", "word"),
        ]),
    ] {
        let error =
            validate_request(&request_fields).expect_err("invalid field forms are rejected");
        let (status, body) = error_json(error).await;
        assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(body["error"]["param"].is_string());
    }
}

#[tokio::test]
async fn repeated_scalar_field_is_400_with_field_param() {
    let request_fields = fields(&[
        ("model", "whisper-1"),
        ("language", "fr"),
        ("language", "en"),
        ("response_format", "json"),
    ]);
    let error = validate_request(&request_fields).expect_err("a repeated scalar is refused");
    let (status, body) = error_json(error).await;
    assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["param"], "language");
}
