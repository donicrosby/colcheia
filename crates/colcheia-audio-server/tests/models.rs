//! Host tests for the served-model constant and the models endpoint.

use std::io::{Read, Write};
use std::net::TcpStream;

use axum::http::StatusCode;
use axum::routing::get;
use axum::Router;
use colcheia_audio_server::models::{accepts_model_id, list_models, SERVED_MODELS};
use serde_json::{json, Value};
use tokio::net::TcpListener;

/// Serve `router` on an ephemeral loopback port, send one `GET /v1/models`
/// request and answer its status, content type and JSON body.
async fn get_models(router: Router) -> (StatusCode, String, Value) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("the test router binds an ephemeral loopback port");
    let address = listener
        .local_addr()
        .expect("the bound listener reports its address");
    let server = tokio::spawn(async move {
        axum::serve(listener, router)
            .await
            .expect("the test router serves");
    });

    let response = tokio::task::spawn_blocking(move || {
        let mut stream =
            TcpStream::connect(address).expect("the client reaches the loopback listener");
        stream
            .write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .expect("the request is written");
        let mut response = Vec::new();
        stream
            .read_to_end(&mut response)
            .expect("the response is read to its end");
        response
    })
    .await
    .expect("the client task finishes");
    server.abort();
    let _ = server.await;

    let head_end = response
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .expect("the response carries a header terminator");
    let head = std::str::from_utf8(&response[..head_end]).expect("the response head is text");
    let mut lines = head.split("\r\n");
    let status = lines
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .expect("the status line carries a numeric status");
    let content_type = lines
        .find_map(|line| line.strip_prefix("content-type: "))
        .expect("the response carries a content type")
        .to_string();
    let body = &response[head_end + 4..];
    let value = serde_json::from_slice(body).expect("the body is JSON");
    (
        StatusCode::from_u16(status).expect("the status is a known status code"),
        content_type,
        value,
    )
}

#[tokio::test]
async fn models_list_shape_and_entry() {
    // Arrange
    let router = Router::new().route("/v1/models", get(list_models));

    // Act
    let (status, content_type, body) = get_models(router).await;

    // Assert
    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type, "application/json");
    assert_eq!(
        body,
        json!({
            "object": "list",
            "data": [{
                "id": "whisper-1",
                "object": "model",
                "created": 1_797_206_400,
                "owned_by": "colcheia",
                "shutdown_date": null
            }]
        })
    );
}

#[test]
fn served_ids_accept_alias_and_engine_id() {
    // The listed id and the engine's own model id are both accepted.
    assert!(accepts_model_id("whisper-1"));
    assert!(accepts_model_id("whisper-large-v3-turbo"));

    // An id outside the constant is refused.
    assert!(!accepts_model_id("whisper-2"));
}

#[test]
fn listed_ids_are_accepted_ids() {
    // Every listed id and every alias is accepted.
    for entry in SERVED_MODELS {
        assert!(
            accepts_model_id(entry.id),
            "the listed id {} is accepted",
            entry.id
        );
        for alias in entry.aliases {
            assert!(accepts_model_id(alias), "the alias {alias} is accepted");
        }
    }

    // Every accepted id is a listed id or an alias of the same constant:
    // acceptance agrees with membership among the constant's names.
    let names: Vec<&str> = SERVED_MODELS
        .iter()
        .flat_map(|entry| std::iter::once(entry.id).chain(entry.aliases.iter().copied()))
        .collect();
    for candidate in [
        "whisper-1",
        "whisper-large-v3-turbo",
        "whisper-large-v3",
        "whisper-2",
        "large-v3-turbo",
        "",
    ] {
        assert_eq!(
            accepts_model_id(candidate),
            names.contains(&candidate),
            "acceptance of {candidate:?} agrees with the constant's ids and aliases"
        );
    }
}
