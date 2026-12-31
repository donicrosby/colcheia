//! A fake transcription engine for the serving tests and the `fake-engine`
//! build.
//!
//! One call is answered with one fixed segment, or failed with the device
//! fault the server's engine-fault latch recognizes: an I/O error whose
//! message is `the device reported a fault`. The fault is a marker file the
//! call checks at call time — `/tmp/colcheia-fault` for the `fake-engine`
//! build — or every call, as the serving tests configure it.

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use colcheia_executor::TranscribedSegment;

/// The marker file whose presence makes [`FaultOnMarker::new`] fail a call:
/// `/tmp/colcheia-fault`.
pub const FAULT_MARKER: &str = "/tmp/colcheia-fault";

/// The text a healthy call answers.
const TEXT: &str = "Good morning.";

/// A fake transcription engine: each call records itself, holds as
/// configured, then answers one fixed segment — or fails with the device
/// fault when the engine faults the call.
#[derive(Clone, Debug)]
pub struct FaultOnMarker {
    fault: FaultTrigger,
    calls_file: Option<PathBuf>,
    started_file: Option<PathBuf>,
    hold: Duration,
}

/// When a call fails.
#[derive(Clone, Debug)]
enum FaultTrigger {
    /// Every call fails.
    EveryCall,
    /// A call fails while the marker file exists at call time.
    Marker(PathBuf),
}

impl FaultOnMarker {
    /// The fake the `fake-engine` build serves: a call fails with the device
    /// fault while [`FAULT_MARKER`] exists at call time, and answers one
    /// fixed segment otherwise.
    pub fn new() -> Self {
        Self {
            fault: FaultTrigger::Marker(PathBuf::from(FAULT_MARKER)),
            calls_file: None,
            started_file: None,
            hold: Duration::ZERO,
        }
    }

    /// Fail every call with the device fault, ignoring any marker file.
    pub fn faulting_every_call(mut self) -> Self {
        self.fault = FaultTrigger::EveryCall;
        self
    }

    /// Append one `call` line to the file at `path` for every call.
    pub fn recording_calls(mut self, path: impl Into<PathBuf>) -> Self {
        self.calls_file = Some(path.into());
        self
    }

    /// Write `in flight` to the file at `path` when a call enters the engine.
    pub fn marking_in_flight(mut self, path: impl Into<PathBuf>) -> Self {
        self.started_file = Some(path.into());
        self
    }

    /// Hold every call for `duration` before it answers or fails.
    pub fn holding(mut self, duration: Duration) -> Self {
        self.hold = duration;
        self
    }

    /// Run one call: answer one fixed segment, or fail with the device fault
    /// when the engine faults this call.
    ///
    /// # Errors
    ///
    /// The device fault, an I/O error whose message is `the device reported
    /// a fault`, while the call fails.
    pub fn call(&self) -> Result<Vec<TranscribedSegment>, io::Error> {
        if let Some(calls_file) = &self.calls_file {
            let mut calls = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(calls_file)
                .expect("the calls file opens");
            calls.write_all(b"call\n").expect("the call is recorded");
        }
        if let Some(started_file) = &self.started_file {
            std::fs::write(started_file, b"in flight").expect("the in-flight file is written");
        }
        if !self.hold.is_zero() {
            std::thread::sleep(self.hold);
        }
        if self.faults() {
            return Err(io::Error::other("the device reported a fault"));
        }
        Ok(vec![TranscribedSegment {
            start: 0.0,
            end: 0.5,
            text: TEXT.to_owned(),
        }])
    }

    /// Whether the engine fails the current call.
    fn faults(&self) -> bool {
        match &self.fault {
            FaultTrigger::EveryCall => true,
            FaultTrigger::Marker(marker) => Path::new(marker).exists(),
        }
    }
}

impl Default for FaultOnMarker {
    fn default() -> Self {
        Self::new()
    }
}
