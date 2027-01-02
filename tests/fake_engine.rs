#![cfg(feature = "fake-engine")]

//! The fake-engine build serves the fake transcription engine: a request is
//! answered, and a fault marker makes the next call latch and end the process
//! with a failure code so the deployment's restart policy starts a fresh one.
//!
//! The built binary runs as a child process, so the exit code and the
//! restart are the operating system's own.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

use colcheia_test_backends::FAULT_MARKER;

/// The multipart boundary of the transcription request.
const BOUNDARY: &str = "colcheia-fake-engine-boundary";
/// The committed audio fixture the request uploads.
const FIXTURE: &str = "passage.wav";
/// How long the server gets to accept its first connection.
const START_DEADLINE: Duration = Duration::from_secs(30);
/// How long the latched process gets to exit.
const EXIT_DEADLINE: Duration = Duration::from_secs(10);

/// A request is answered; the marker makes the next call latch and the
/// process exit with a failure code; a fresh start with the marker removed
/// serves again.
#[test]
fn a_fault_marker_latches_the_fake_engine_and_the_process_exits_with_failure() {
    // A marker left by an interrupted run would fault the first request.
    let _marker = MarkerGuard::clear();

    let address = free_loopback_address();
    let mut server = ChildGuard::spawn(address);

    wait_for_listening(server.child(), address);
    let (status, body) = request_transcription(address);
    assert_eq!(
        status, 200,
        "the fake engine answers the transcription: {body}"
    );
    assert!(
        body.contains("Good morning."),
        "the answer carries the fake transcript: {body}"
    );

    // The fault: the marker file exists when the next call reaches the fake.
    std::fs::write(FAULT_MARKER, b"").expect("the fault marker is written");
    let faulted_at = Instant::now();
    let (status, body) = request_transcription(address);
    assert_eq!(
        status, 500,
        "the faulting call answers the internal-error envelope: {body}"
    );
    assert!(
        body.contains("server_error"),
        "the faulting call answers the server-error class: {body}"
    );

    // The engine error latches the serving state and ends the process with a
    // failure code so the restart policy starts a fresh one.
    let status = wait_for_exit(server.child(), faulted_at + EXIT_DEADLINE);
    assert_eq!(
        status.code(),
        Some(1),
        "the latched fault exits with code 1: {status}"
    );
    assert!(
        faulted_at.elapsed() <= EXIT_DEADLINE,
        "the process exits within 10 s of the fault: {:?}",
        faulted_at.elapsed()
    );

    // The startup log names the engine that was constructed.
    let output = server.take_output();
    let stdout = plain(&String::from_utf8_lossy(&output.stdout));
    assert!(
        stdout.contains("the transcription engine is constructed")
            && stdout.contains("engine=fake"),
        "the startup log names the fake engine: {stdout}"
    );

    // Remove the marker before the next start: a fresh process serves again.
    std::fs::remove_file(FAULT_MARKER).expect("the fault marker is removed");
    let address = free_loopback_address();
    let mut restarted = ChildGuard::spawn(address);
    wait_for_listening(restarted.child(), address);
    let (status, body) = request_transcription(address);
    assert_eq!(
        status, 200,
        "a fresh start with the marker removed serves again: {body}"
    );
}

/// A free loopback address for the server to bind.
fn free_loopback_address() -> SocketAddr {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("a free loopback port binds");
    listener
        .local_addr()
        .expect("the listener has a local address")
}

/// The server child, killed when the scenario ends, so a failed assertion
/// leaves no server process behind.
struct ChildGuard(Option<Child>);

impl ChildGuard {
    /// Start the built binary against `address`. The environment is cleared
    /// so an exported variable cannot steer the run; the fake model input is
    /// the only argument the fake does not read.
    fn spawn(address: SocketAddr) -> Self {
        let child = Command::new(env!("CARGO_BIN_EXE_colcheia"))
            .args(["--bind", &address.to_string(), "--model", "fake"])
            .env_clear()
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the fake-engine binary starts");
        Self(Some(child))
    }

    fn child(&mut self) -> &mut Child {
        self.0.as_mut().expect("the child is running")
    }

    /// Collect the exited child's status and output.
    fn take_output(&mut self) -> Output {
        self.0
            .take()
            .expect("the child is running")
            .wait_with_output()
            .expect("the child's output is read")
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(child) = &mut self.0 {
            if let Ok(None) = child.try_wait() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

/// The fault marker removed when the scenario ends, so a failed assertion
/// leaves no marker behind.
struct MarkerGuard;

impl MarkerGuard {
    fn clear() -> Self {
        let _ = std::fs::remove_file(FAULT_MARKER);
        Self
    }
}

impl Drop for MarkerGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(FAULT_MARKER);
    }
}

/// Wait until the child accepts a connection, failing early when it exits.
fn wait_for_listening(child: &mut Child, address: SocketAddr) {
    let deadline = Instant::now() + START_DEADLINE;
    loop {
        if let Some(status) = child.try_wait().expect("the child's status is readable") {
            let mut stderr = String::new();
            if let Some(mut stream) = child.stderr.take() {
                let _ = stream.read_to_string(&mut stderr);
            }
            panic!("the server exited before it listened: {status}: {stderr}");
        }
        if TcpStream::connect_timeout(&address, Duration::from_millis(200)).is_ok() {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "the server did not listen within 30 s"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Wait for the child to exit, failing when the deadline passes first.
fn wait_for_exit(child: &mut Child, deadline: Instant) -> std::process::ExitStatus {
    loop {
        if let Some(status) = child.try_wait().expect("the child's status is readable") {
            return status;
        }
        assert!(
            Instant::now() < deadline,
            "the process did not exit within 10 s",
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// The captured output without the terminal styling the subscriber wraps
/// field names and values in.
fn plain(text: &str) -> String {
    let mut plain = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(character) = chars.next() {
        if character == '\u{1b}' {
            for next in chars.by_ref() {
                if next.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            plain.push(character);
        }
    }
    plain
}

/// Send one transcription request and read the whole response.
fn request_transcription(address: SocketAddr) -> (u16, String) {
    let mut stream = TcpStream::connect(address).expect("the server accepts the connection");
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .expect("the response read timeout is set");
    send_transcription_request(&mut stream, address);
    read_response(&mut stream).expect("the transcription is answered")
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
