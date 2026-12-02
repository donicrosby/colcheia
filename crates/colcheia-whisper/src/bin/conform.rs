//! The conformance harness binary.
//!
//! This stage prints the crate version only; the golden-logits, frontend
//! sub-test and property runs are filled in by the conformance-harness package
//! of the milestone (spec `spec/m1-whisper-encoder.md` §6).

fn main() {
    println!("colcheia-whisper {}", env!("CARGO_PKG_VERSION"));
}
