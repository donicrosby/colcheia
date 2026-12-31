#![cfg(unix)]

//! The server stops on SIGTERM and SIGINT: it stops accepting connections,
//! lets the request already in flight finish, and exits 0 before any grace
//! period runs out.
//!
//! The server runs in a child process of this test executable — the pattern
//! the intake test uses — so the signal, the drain and the exit code are the
//! operating system's own.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::Arc;
use std::time::{Duration, Instant};

use colcheia::server::admit::{Admission, AdmissionLimits};
use colcheia::server::auth::Auth;
use colcheia::server::error::ApiError;
use colcheia::server::intake::{DecodedAudio, IntakeLimits};
use colcheia::server::validate::TranscriptionOptions;
use colcheia::server::{router_with_limits, Transcriber};
use colcheia_executor::TranscribedSegment;

/// The marker that turns the child test into the serving side.
const CHILD: &str = "COLCHEIA_SHUTDOWN_CHILD";
/// The file the child writes its listening address into.
const ADDRESS_FILE: &str = "COLCHEIA_SHUTDOWN_ADDRESS_FILE";
/// The file the stub engine writes when a request reaches it.
const STARTED_FILE: &str = "COLCHEIA_SHUTDOWN_STARTED_FILE";
const BOUNDARY: &str = "colcheia-shutdown-boundary";
const FIXTURE: &str = "passage.wav";
/// How long the stub engine holds the transcription in flight, so the signal
/// arrives while the request is still being answered.
const IN_FLIGHT: Duration = Duration::from_millis(1500);
/// The exit deadline: well inside any grace period.
const EXIT_DEADLINE: Duration = Duration::from_secs(10);

/// The engine the child serves: records that a request reached it, holds the
/// request in flight, then answers one segment.
struct SlowEngine {
    started_file: PathBuf,
}

impl Transcriber for SlowEngine {
    fn transcribe(
        &self,
        _audio: &DecodedAudio,
        _options: &TranscriptionOptions,
    ) -> Result<Vec<TranscribedSegment>, ApiError> {
        std::fs::write(&self.started_file, b"in flight").expect("the in-flight marker is written");
        std::thread::sleep(IN_FLIGHT);
        Ok(vec![TranscribedSegment {
            start: 0.0,
            end: 0.5,
            text: "Good morning.".to_owned(),
        }])
    }
}

/// The serving side of the scenario: serve the router on a free loopback
/// port until a termination signal arrives, then finish with the outcome of
/// the drain. Without the child marker this is a no-op — the parent tests
/// run the scenario and spawn this test in its child mode.
#[tokio::test(flavor = "multi_thread")]
async fn the_server_serves_until_a_termination_signal_arrives() {
    if std::env::var_os(CHILD).is_none() {
        return;
    }
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .init();
    let address_file =
        PathBuf::from(std::env::var_os(ADDRESS_FILE).expect("the child names the address file"));
    let started_file =
        PathBuf::from(std::env::var_os(STARTED_FILE).expect("the child names the started file"));
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
        .await
        .expect("a free loopback port binds");
    let address = listener
        .local_addr()
        .expect("the listener has a local address");
    std::fs::write(&address_file, address.to_string()).expect("the listening address is written");
    let router = router_with_limits(
        Arc::new(SlowEngine { started_file }),
        Auth::unauthed(),
        Admission::new(AdmissionLimits::default()),
        IntakeLimits::default(),
    );
    colcheia::server::shutdown::serve(listener, router)
        .await
        .expect("the server serves until a termination signal arrives");
}

/// The two signals that stop the server.
#[derive(Clone, Copy)]
enum StopSignal {
    Interrupt,
    Terminate,
}

impl StopSignal {
    fn name(self) -> &'static str {
        match self {
            Self::Interrupt => "SIGINT",
            Self::Terminate => "SIGTERM",
        }
    }
}

#[test]
fn sigterm_drains_the_in_flight_request_and_exits_zero() {
    assert_graceful_stop(StopSignal::Terminate);
}

#[test]
fn sigint_drains_the_in_flight_request_and_exits_zero() {
    assert_graceful_stop(StopSignal::Interrupt);
}

/// The scenario, once per signal: a request is in flight when the signal
/// arrives, a new connection after the signal is refused, the in-flight
/// request answers its normal response, and the process exits 0 within the
/// deadline.
fn assert_graceful_stop(signal: StopSignal) {
    let work = std::env::temp_dir().join(format!(
        "colcheia-shutdown-{}-{}",
        std::process::id(),
        signal.name(),
    ));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).expect("the scenario directory is created");
    let address_file = work.join("address");
    let started_file = work.join("started");

    let mut child = ChildGuard(
        Command::new(std::env::current_exe().expect("the test executable is available"))
            .args([
                "--exact",
                "the_server_serves_until_a_termination_signal_arrives",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env(ADDRESS_FILE, &address_file)
            .env(STARTED_FILE, &started_file)
            .spawn()
            .expect("the child server starts"),
    );

    let address = wait_for_address(&mut child.0, &address_file);
    let mut stream =
        TcpStream::connect(address).expect("the server accepts the request connection");
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .expect("the response read timeout is set");
    send_transcription_request(&mut stream, address);

    wait_for_started(&mut child.0, &started_file);
    let signaled_at = Instant::now();
    send_signal(&child.0, signal);

    assert!(
        wait_until_refused(address, Duration::from_secs(5)),
        "a new connection after the signal is refused",
    );

    let (status, body) = read_response(&mut stream).expect("the in-flight request is answered");
    assert_eq!(
        status, 200,
        "the in-flight request answers its normal status: {body}"
    );
    assert!(
        body.contains("Good morning."),
        "the in-flight request answers its transcript: {body}"
    );

    let status = wait_for_exit(&mut child.0, signaled_at + EXIT_DEADLINE);
    assert!(
        status.success(),
        "the process exits 0 after the drain: {status}"
    );
    assert!(
        signaled_at.elapsed() <= EXIT_DEADLINE,
        "the process exits within 10 s of the signal: {:?}",
        signaled_at.elapsed()
    );

    let _ = std::fs::remove_dir_all(&work);
}

/// Kills the child when the scenario ends, so a failed assertion leaves no
/// server process behind.
struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Ok(None) = self.0.try_wait() {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

/// Wait until the child has written its listening address, failing early
/// when the child exits.
fn wait_for_address(child: &mut Child, address_file: &Path) -> SocketAddr {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Ok(text) = std::fs::read_to_string(address_file) {
            if let Ok(address) = text.trim().parse::<SocketAddr>() {
                return address;
            }
        }
        assert_child_running(child, "the listening address was written");
        assert!(
            Instant::now() < deadline,
            "the child wrote no listening address in 30 s",
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Wait until the stub engine reports the transcription in flight, failing
/// early when the child exits.
fn wait_for_started(child: &mut Child, started_file: &Path) {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if started_file.exists() {
            return;
        }
        assert_child_running(child, "the request reached the engine");
        assert!(
            Instant::now() < deadline,
            "the request did not reach the engine in 30 s",
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn assert_child_running(child: &mut Child, what: &str) {
    if let Some(status) = child.try_wait().expect("the child's status is readable") {
        panic!("the child exited before {what}: {status}");
    }
}

/// Write one transcription request over the socket: the multipart form the
/// serving route reads, with `Connection: close` so the server ends the
/// connection after the response.
fn send_transcription_request(stream: &mut TcpStream, address: SocketAddr) {
    let audio = std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(FIXTURE),
    )
    .expect("the committed audio fixture is readable");
    let body = multipart_body(&audio);
    let head = format!(
        "POST /v1/audio/transcriptions HTTP/1.1\r\n\
         Host: {address}\r\n\
         Content-Type: multipart/form-data; boundary={BOUNDARY}\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n",
        body.len(),
    );
    stream
        .write_all(head.as_bytes())
        .expect("the request head is written");
    stream
        .write_all(&body)
        .expect("the request body is written");
    stream.flush().expect("the request is flushed");
}

/// The multipart form: the served model and the uploaded audio file.
fn multipart_body(audio: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(
        format!(
            "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{FIXTURE}\"\r\nContent-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(audio);
    body.extend_from_slice(format!("\r\n--{BOUNDARY}--\r\n").as_bytes());
    body
}

/// Send the signal to the child process.
fn send_signal(child: &Child, signal: StopSignal) {
    let status = Command::new("kill")
        .arg(format!("-{}", signal.name()))
        .arg(child.id().to_string())
        .status()
        .expect("the signal is sent");
    assert!(status.success(), "the signal command failed: {status}");
}

/// Poll until a new connection to the address is refused.
fn wait_until_refused(address: SocketAddr, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        match TcpStream::connect_timeout(&address, Duration::from_millis(200)) {
            Ok(_) => {
                if Instant::now() >= deadline {
                    return false;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(error) => return error.kind() == std::io::ErrorKind::ConnectionRefused,
        }
    }
}

/// Read the whole response to the request and split its status from its body.
fn read_response(stream: &mut TcpStream) -> std::io::Result<(u16, String)> {
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw)?;
    if raw.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "the connection closed without an answer",
        ));
    }
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, body) = text.split_once("\r\n\r\n").ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "the response carries no header terminator",
        )
    })?;
    let status_line = head.lines().next().unwrap_or_default();
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("the status line is unreadable: {status_line:?}"),
            )
        })?;
    Ok((status, body.to_owned()))
}

/// Wait for the child to exit, failing when the deadline passes first.
fn wait_for_exit(child: &mut Child, deadline: Instant) -> std::process::ExitStatus {
    loop {
        if let Some(status) = child.try_wait().expect("the child's status is readable") {
            return status;
        }
        assert!(
            Instant::now() < deadline,
            "the process did not exit within 10 s of the signal",
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}
