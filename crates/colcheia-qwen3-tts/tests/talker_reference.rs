//! The talker's committed reference logits are the shapes the decoder needs.
//!
//! The fixture beside the crate is one fixed utterance captured from the
//! `qwen-tts` reference: the talker's input embedding sequence for the prompt,
//! one input row per decode step, and the codec head's raw per-step logits.
//! The decoder's parity check compares its own logits against this file, so
//! the file's shapes and its values are what a reader trusts before anything
//! else: every tensor it names is present, carries the recorded shape and
//! dtype, and holds finite numbers.

use safetensors::tensor::Dtype;
use safetensors::SafeTensors;

/// The reference fixture the talker's logits are compared against.
const TALKER_REFERENCE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/custom-voice-0.6b/talker/talker.safetensors"
);

/// Every tensor the fixture carries, with its shape and dtype.
///
/// The prompt's composed input embedding sequence, one input row per decode
/// step, the codec head's raw per-step logits, the decoded codebook-0 tokens
/// and the tokenized prompt's text-side ids.
const RECORDED: &[(&str, &[usize], Dtype)] = &[
    ("prefill_inputs", &[21, 1024], Dtype::F32),
    ("step_inputs", &[5, 1024], Dtype::F32),
    ("logits", &[6, 3072], Dtype::F32),
    ("codec_ids", &[6], Dtype::I32),
    ("prompt_ids", &[18], Dtype::I32),
];

/// The fixture loads and carries every recorded tensor at its shape.
#[test]
fn the_reference_fixture_carries_the_recorded_tensors() {
    let bytes = std::fs::read(TALKER_REFERENCE).expect("the talker reference fixture reads");
    let tensors = SafeTensors::deserialize(&bytes).expect("the fixture parses as safetensors");

    for (name, shape, dtype) in RECORDED {
        let view = tensors
            .tensor(name)
            .unwrap_or_else(|_| panic!("the fixture carries `{name}`"));
        assert_eq!(view.shape(), *shape, "`{name}` carries its recorded shape");
        assert_eq!(view.dtype(), *dtype, "`{name}` carries its recorded dtype");
    }
}

/// Every floating-point tensor the fixture carries holds finite numbers.
#[test]
fn the_reference_fixture_holds_finite_values() {
    let bytes = std::fs::read(TALKER_REFERENCE).expect("the talker reference fixture reads");
    let tensors = SafeTensors::deserialize(&bytes).expect("the fixture parses as safetensors");

    for (name, _, dtype) in RECORDED {
        if *dtype != Dtype::F32 {
            continue;
        }
        let view = tensors.tensor(name).expect("the tensor is present");
        let (words, _) = view.data().as_chunks::<4>();
        for (index, word) in words.iter().enumerate() {
            let value = f32::from_le_bytes(*word);
            assert!(
                value.is_finite(),
                "`{name}` holds a finite value at index {index}"
            );
        }
    }
}
