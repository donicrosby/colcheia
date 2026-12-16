//! The streaming detector: one probability per frame, with carried context and state.

use std::path::Path;

use burn::nn::LstmState;
use burn::tensor::{DType, Device, Tensor, TensorData};

use crate::framing::{DetectorConfig, FramingConfig, WeightsFile};
use crate::loader::{load_network, load_network_from_bytes, LoadError};
use crate::network::VoiceActivityNetwork;

/// An error a detector returns while scoring samples.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DetectorError {
    /// A frame carries a different number of new samples than the framing
    /// declares.
    FrameLength {
        /// The number of new samples the framing declares.
        expected: usize,
        /// The number of new samples the caller passed.
        got: usize,
    },
    /// The device refused the frame's tensor or the forward's result.
    Tensor {
        /// The failure the tensor layer reported.
        message: String,
    },
    /// The fused recurrent step could not allocate after a device launch.
    Recurrent {
        /// The allocation failure reported by the tensor backend.
        message: String,
    },
}

impl std::fmt::Display for DetectorError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::FrameLength { expected, got } => write!(
                formatter,
                "a frame carries {got} new samples, but the framing declares {expected}"
            ),
            Self::Tensor { message } => {
                write!(formatter, "the tensor layer refused the frame: {message}")
            }
            Self::Recurrent { message } => write!(formatter, "{message}"),
        }
    }
}

impl std::error::Error for DetectorError {}

/// A streaming voice-activity detector.
///
/// Each call to [`score_frame`](Self::score_frame) prefixes the frame with the
/// trailing context samples of the previous frame's new samples (zeros for the
/// first), carries the recurrent cell state, and returns one speech
/// probability. [`score_recording`](Self::score_recording) starts from zero
/// state, so a new recording never inherits the previous one's context or
/// state; a partial last frame is zero-padded to a whole frame.
#[derive(Debug)]
pub struct VoiceActivityDetector {
    network: VoiceActivityNetwork,
    framing: FramingConfig,
    weights_file: WeightsFile,
    device: Device,
    context: Vec<f32>,
    state: Option<LstmState<2>>,
}

impl VoiceActivityDetector {
    /// Build a detector around a network.
    pub fn new(network: VoiceActivityNetwork, weights_file: WeightsFile, device: Device) -> Self {
        let framing = network.framing();
        Self {
            context: vec![0.0; framing.context_samples()],
            network,
            framing,
            weights_file,
            device,
            state: None,
        }
    }

    /// Load a detector from a weights file.
    ///
    /// # Errors
    ///
    /// Returns the loader's error when the file's header does not prove the
    /// key equality or a tensor cannot be read after the proof.
    pub fn from_file(
        path: impl AsRef<Path>,
        device: &Device,
        config: &DetectorConfig,
    ) -> Result<Self, LoadError> {
        let (network, _proof) = load_network(path, device, config)?;
        Ok(Self::new(network, config.weights_file(), device.clone()))
    }

    /// Load a detector from a weights file held in memory.
    ///
    /// # Errors
    ///
    /// As [`from_file`](Self::from_file).
    pub fn from_bytes(
        bytes: &[u8],
        device: &Device,
        config: &DetectorConfig,
    ) -> Result<Self, LoadError> {
        let (network, _proof) = load_network_from_bytes(bytes, device, config)?;
        Ok(Self::new(network, config.weights_file(), device.clone()))
    }

    /// The framing the detector runs with.
    pub const fn framing(&self) -> FramingConfig {
        self.framing
    }

    /// The weights file the detector was loaded from.
    pub const fn weights_file(&self) -> WeightsFile {
        self.weights_file
    }

    /// The context prefixed to the next frame.
    pub fn context(&self) -> &[f32] {
        &self.context
    }

    /// Reset the context and the recurrent state for a new recording.
    pub fn reset(&mut self) {
        self.context.fill(0.0);
        self.state = None;
    }

    /// Frame a whole recording on the host as one framed input.
    ///
    /// Row `i` holds the trailing context samples of frame `i - 1`'s new
    /// samples followed by its new samples; the first row's context is zeros,
    /// and a partial last frame is zero-padded to a whole frame. The rows are
    /// returned flattened, `frame_samples()` per row.
    fn framed_recording(&self, samples: &[f32]) -> Vec<f32> {
        let context_samples = self.framing.context_samples();
        let new_samples = self.framing.new_samples();
        let frame_samples = self.framing.frame_samples();
        let frames = samples.len().div_ceil(new_samples);
        let mut framed = vec![0.0; frames * frame_samples];
        let mut offset = 0;
        for (index, row) in framed.chunks_exact_mut(frame_samples).enumerate() {
            if index > 0 {
                row[..context_samples].copy_from_slice(&samples[offset - context_samples..offset]);
            }
            let new = (samples.len() - offset).min(new_samples);
            row[context_samples..context_samples + new]
                .copy_from_slice(&samples[offset..offset + new]);
            offset += new;
        }
        framed
    }

    /// Score one frame of new samples, carrying context and state across calls.
    ///
    /// # Errors
    ///
    /// Returns [`DetectorError::FrameLength`] when the frame is not exactly
    /// the framing's new-sample count, and [`DetectorError::Tensor`] when the
    /// device refuses the input or the forward's result.
    pub fn score_frame(&mut self, new_samples: &[f32]) -> Result<f32, DetectorError> {
        let expected = self.framing.new_samples();
        if new_samples.len() != expected {
            return Err(DetectorError::FrameLength {
                expected,
                got: new_samples.len(),
            });
        }

        let mut framed = Vec::with_capacity(self.framing.frame_samples());
        framed.extend_from_slice(&self.context);
        framed.extend_from_slice(new_samples);
        let input = Tensor::<2>::from_data(
            TensorData::new(framed, [1, self.framing.frame_samples()]),
            (&self.device, DType::F32),
        );
        let (probabilities, next_state) =
            self.network
                .forward(input, self.state.take())
                .map_err(|error| DetectorError::Recurrent {
                    message: error.to_string(),
                })?;
        let values = probabilities
            .reshape([1])
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|error| DetectorError::Tensor {
                message: error.to_string(),
            })?;
        let probability = *values.first().ok_or_else(|| DetectorError::Tensor {
            message: "the forward returned no probability".to_owned(),
        })?;

        let context_samples = self.framing.context_samples();
        let trailing = &new_samples[new_samples.len() - context_samples..];
        self.context.copy_from_slice(trailing);
        self.state = Some(next_state);
        Ok(probability)
    }

    /// Score a whole recording from zero state, one frame at a time.
    ///
    /// The recording is framed on the host as one input and uploaded once; the
    /// network steps once per frame on the device with the recurrent state
    /// carried there, and the probabilities are read back once. A partial last
    /// frame is zero-padded to a whole frame. An empty recording scores no
    /// frame and returns an empty vector.
    ///
    /// # Errors
    ///
    /// As [`score_frame`](Self::score_frame).
    pub fn score_recording(&mut self, samples: &[f32]) -> Result<Vec<f32>, DetectorError> {
        self.reset();
        let framed = self.framed_recording(samples);
        if framed.is_empty() {
            return Ok(Vec::new());
        }
        let frame_samples = self.framing.frame_samples();
        let frames = framed.len() / frame_samples;
        let trailing_context = framed[framed.len() - self.framing.context_samples()..].to_vec();
        let input = Tensor::<2>::from_data(
            TensorData::new(framed, [frames, frame_samples]),
            (&self.device, DType::F32),
        );

        // The rows are parallel streams under one state, while a recording is
        // a sequence under carried state: each frame is one row's forward, and
        // the state stays on the device between them.
        let mut state = None;
        let mut probabilities = Vec::with_capacity(frames);
        for index in 0..frames {
            let (probability, next_state) = self
                .network
                .forward(input.clone().narrow(0, index, 1), state.take())
                .map_err(|error| DetectorError::Recurrent {
                    message: error.to_string(),
                })?;
            probabilities.push(probability);
            state = Some(next_state);
        }
        let values = Tensor::cat(probabilities, 1)
            .reshape([frames])
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|error| DetectorError::Tensor {
                message: error.to_string(),
            })?;

        self.context.copy_from_slice(&trailing_context);
        self.state = state;
        Ok(values)
    }

    /// Score a whole recording with the encoder run once over every row.
    ///
    /// The recording is framed on the host as one input and uploaded once; the
    /// encoder's layers each pass over every frame's row once, and the
    /// recurrence then steps row by row over the precomputed encoder outputs,
    /// carrying its state. The probabilities are read back once. This is
    /// [`score_recording`](Self::score_recording) with the encoder batched: the
    /// per-frame path stays live and the two agree frame for frame.
    ///
    /// The path is backend-agnostic by construction: it composes the same
    /// tensor operations on the device the detector was built on, with no
    /// runtime match and no backend name. The runtimes it has been measured on
    /// are a record, not a gate.
    ///
    /// # Errors
    ///
    /// As [`score_recording`](Self::score_recording).
    pub fn score_recording_batched(&mut self, samples: &[f32]) -> Result<Vec<f32>, DetectorError> {
        self.reset();
        let framed = self.framed_recording(samples);
        if framed.is_empty() {
            return Ok(Vec::new());
        }
        let frame_samples = self.framing.frame_samples();
        let frames = framed.len() / frame_samples;
        let trailing_context = framed[framed.len() - self.framing.context_samples()..].to_vec();
        let input = Tensor::<2>::from_data(
            TensorData::new(framed, [frames, frame_samples]),
            (&self.device, DType::F32),
        );
        let encoded = self.network.encode_rows(input);
        let mut state = None;
        let mut probabilities = Vec::with_capacity(frames);
        for index in 0..frames {
            // A view of one row's precomputed output: the encoder sequence is
            // owned once and read by reference, never copied per frame.
            let row = encoded.clone().narrow(1, index, 1);
            let (probability, next_state) = self
                .network
                .forward_encoded(row, state.take())
                .map_err(|error| DetectorError::Recurrent {
                    message: error.to_string(),
                })?;
            probabilities.push(probability);
            state = Some(next_state);
        }
        let probabilities = Tensor::cat(probabilities, 1).reshape([frames]);
        let values = probabilities
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|error| DetectorError::Tensor {
                message: error.to_string(),
            })?;

        self.context.copy_from_slice(&trailing_context);
        self.state = state;
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framing::DetectorConfig;

    fn constructed_waveform(samples: usize, seed: u32) -> Vec<f32> {
        (0..samples)
            .map(|index| {
                let value = (index as u32)
                    .wrapping_mul(37)
                    .wrapping_add(seed.wrapping_mul(101))
                    % 1009;
                value as f32 / 1009.0 - 0.5
            })
            .collect()
    }

    fn release_detector() -> (VoiceActivityDetector, Device) {
        let device = Device::flex();
        let tensors = crate::loader::test_support::release_tensors();
        let bytes = crate::loader::test_support::safetensors_bytes(&tensors);
        let config = DetectorConfig::for_file(WeightsFile::ReleaseSafetensors);
        let (network, _proof) = load_network_from_bytes(&bytes, &device, &config)
            .expect("the synthetic release file loads");
        (
            VoiceActivityDetector::new(network, WeightsFile::ReleaseSafetensors, device.clone()),
            device,
        )
    }

    /// The inputs `score_frame` builds, one per frame, from the same samples:
    /// the running context, the new samples, and the zero-padded tail.
    fn frame_by_frame_inputs(detector: &VoiceActivityDetector, samples: &[f32]) -> Vec<Vec<f32>> {
        let framing = detector.framing();
        let new_samples = framing.new_samples();
        let context_samples = framing.context_samples();
        let mut context = vec![0.0; context_samples];
        let mut inputs = Vec::new();
        let mut offset = 0;
        while offset + new_samples <= samples.len() {
            let frame = &samples[offset..offset + new_samples];
            let mut input = Vec::with_capacity(framing.frame_samples());
            input.extend_from_slice(&context);
            input.extend_from_slice(frame);
            inputs.push(input);
            context.copy_from_slice(&frame[new_samples - context_samples..]);
            offset += new_samples;
        }
        let remainder = samples.len() - offset;
        if remainder > 0 {
            let mut last_frame = vec![0.0; new_samples];
            last_frame[..remainder].copy_from_slice(&samples[offset..]);
            let mut input = Vec::with_capacity(framing.frame_samples());
            input.extend_from_slice(&context);
            input.extend_from_slice(&last_frame);
            inputs.push(input);
        }
        inputs
    }

    #[test]
    fn the_whole_recording_framing_matches_frame_by_frame() {
        let (detector, _device) = release_detector();
        let framing = detector.framing();
        let cases = [
            (
                "several whole frames",
                constructed_waveform(framing.new_samples() * 3, 5),
            ),
            (
                "a partial tail",
                constructed_waveform(framing.new_samples() * 2 + 100, 13),
            ),
            (
                "shorter than one frame",
                constructed_waveform(framing.new_samples() - 1, 17),
            ),
        ];
        for (case, samples) in cases {
            let expected = frame_by_frame_inputs(&detector, &samples);
            let framed = detector.framed_recording(&samples);
            assert_eq!(
                framed.len(),
                expected.len() * framing.frame_samples(),
                "{case}: the helper frames every frame once"
            );
            for (index, (row, expected_row)) in framed
                .chunks_exact(framing.frame_samples())
                .zip(&expected)
                .enumerate()
            {
                assert_eq!(
                    row,
                    expected_row.as_slice(),
                    "{case}: row {index} is the input score_frame builds"
                );
            }
        }
    }

    #[test]
    fn context_and_state_carry_across_frames() {
        let (mut frame_by_frame, _device) = release_detector();
        let (mut one_call, _device) = release_detector();
        let framing = frame_by_frame.framing();
        let samples = constructed_waveform(framing.new_samples() * 3, 7);
        let frames: Vec<&[f32]> = samples.chunks_exact(framing.new_samples()).collect();

        assert!(
            frame_by_frame.context().iter().all(|value| *value == 0.0),
            "the first frame's context is zeros"
        );

        let mut stepped = Vec::new();
        for frame in &frames {
            stepped.push(
                frame_by_frame
                    .score_frame(frame)
                    .expect("score a constructed frame"),
            );
            assert_eq!(
                frame_by_frame.context(),
                &frame[frame.len() - framing.context_samples()..],
                "the context after a frame is that frame's new samples' trailing samples"
            );
        }
        let in_one_call = one_call
            .score_recording(&samples)
            .expect("score the constructed recording");

        assert_eq!(stepped.len(), in_one_call.len());
        for (stepped_probability, called_probability) in stepped.iter().zip(&in_one_call) {
            assert_eq!(
                stepped_probability.to_bits(),
                called_probability.to_bits(),
                "frame-by-frame and one-call scoring agree exactly"
            );
        }
        assert_eq!(
            one_call.context(),
            &samples[samples.len() - framing.context_samples()..],
            "the whole-recording call leaves the last frame's trailing context"
        );

        // The second frame scored with the state the first frame left must not
        // equal the same frame on a detector whose context is identical but
        // whose recurrent state is zero: the carried state reaches the forward.
        let (mut zero_state, _device) = release_detector();
        zero_state
            .score_frame(frames[0])
            .expect("score the first frame to reach its trailing context");
        zero_state.state = None;
        assert_eq!(
            zero_state.context(),
            &frames[0][frames[0].len() - framing.context_samples()..],
            "the zero-state run starts from the first frame's trailing context"
        );
        let from_zero_state = zero_state
            .score_frame(frames[1])
            .expect("score the second frame from zero state");
        assert_ne!(
            stepped[1].to_bits(),
            from_zero_state.to_bits(),
            "the second frame's probability depends on the first frame's recurrent state"
        );
    }

    #[test]
    fn a_new_recording_starts_from_zero_state() {
        let (mut reused, _device) = release_detector();
        let (mut fresh, _device) = release_detector();
        let framing = reused.framing();
        let first = constructed_waveform(framing.new_samples() * 2, 11);
        let second = constructed_waveform(framing.new_samples() * 2 + 97, 29);

        let first_probabilities = reused
            .score_recording(&first)
            .expect("score the first recording");
        assert_eq!(first_probabilities.len(), 2);
        let second_on_reused = reused
            .score_recording(&second)
            .expect("score the second recording without an explicit reset");
        let second_on_fresh = fresh
            .score_recording(&second)
            .expect("score the second recording on a fresh detector");

        assert_eq!(second_on_reused.len(), second_on_fresh.len());
        for (reused_probability, fresh_probability) in second_on_reused.iter().zip(&second_on_fresh)
        {
            assert_eq!(
                reused_probability.to_bits(),
                fresh_probability.to_bits(),
                "a second recording starts from zero state"
            );
        }
    }

    #[test]
    fn a_partial_last_frame_is_zero_padded_to_a_whole_frame() {
        let (mut detector, _device) = release_detector();
        let framing = detector.framing();
        let full_frames = 2;
        let remainder = 100;
        let samples = constructed_waveform(framing.new_samples() * full_frames + remainder, 3);

        let probabilities = detector
            .score_recording(&samples)
            .expect("score the constructed recording");
        assert_eq!(probabilities.len(), full_frames + 1);

        let (mut expected_detector, _device) = release_detector();
        for frame in
            samples[..framing.new_samples() * full_frames].chunks_exact(framing.new_samples())
        {
            expected_detector
                .score_frame(frame)
                .expect("score a full frame");
        }
        let mut last_frame = vec![0.0; framing.new_samples()];
        last_frame[..remainder].copy_from_slice(&samples[full_frames * framing.new_samples()..]);
        let expected = expected_detector
            .score_frame(&last_frame)
            .expect("score the zero-padded last frame");
        assert_eq!(
            probabilities[full_frames].to_bits(),
            expected.to_bits(),
            "the partial last frame is scored as a zero-padded whole frame"
        );
        assert!(
            detector.context().iter().all(|value| *value == 0.0),
            "the padded frame's trailing context is zeros"
        );
    }

    #[test]
    fn a_frame_count_follows_whole_frames_and_a_partial_tail() {
        let (mut detector, _device) = release_detector();
        let frame = detector.framing().new_samples();

        let empty = detector.score_recording(&[]).expect("score nothing");
        assert!(empty.is_empty());

        let one = detector
            .score_recording(&vec![0.0; frame])
            .expect("score one exact frame");
        assert_eq!(one.len(), 1);

        let one_padded = detector
            .score_recording(&vec![0.0; frame - 1])
            .expect("score a partial frame");
        assert_eq!(one_padded.len(), 1);

        let two = detector
            .score_recording(&vec![0.0; frame + 1])
            .expect("score one frame and a one-sample tail");
        assert_eq!(two.len(), 2);
    }

    /// The probabilities `score_frame` returns, frame by frame, for the same
    /// samples: whole frames and the zero-padded tail.
    fn frame_by_frame_probabilities(
        detector: &mut VoiceActivityDetector,
        samples: &[f32],
    ) -> Vec<f32> {
        let new_samples = detector.framing().new_samples();
        let mut probabilities = Vec::new();
        for frame in samples.chunks_exact(new_samples) {
            probabilities.push(
                detector
                    .score_frame(frame)
                    .expect("score a constructed frame"),
            );
        }
        let remainder = samples.len() % new_samples;
        if remainder > 0 {
            let mut last_frame = vec![0.0; new_samples];
            last_frame[..remainder].copy_from_slice(&samples[samples.len() - remainder..]);
            probabilities.push(
                detector
                    .score_frame(&last_frame)
                    .expect("score the zero-padded tail"),
            );
        }
        probabilities
    }

    #[test]
    fn the_whole_recording_scores_as_frame_by_frame() {
        let (mut whole, _device) = release_detector();
        let (mut frame_by_frame, _device) = release_detector();
        let framing = whole.framing();
        let samples = constructed_waveform(framing.new_samples() * 4 + 137, 41);

        let probabilities = whole
            .score_recording(&samples)
            .expect("score the whole recording");
        let expected = frame_by_frame_probabilities(&mut frame_by_frame, &samples);

        assert_eq!(probabilities.len(), expected.len());
        for (index, (probability, expected_probability)) in
            probabilities.iter().zip(&expected).enumerate()
        {
            assert_eq!(
                probability.to_bits(),
                expected_probability.to_bits(),
                "frame {index}: the whole-recording call returns what the frame-by-frame call returns"
            );
        }
    }

    #[test]
    fn a_frame_of_the_wrong_length_is_refused() {
        let (mut detector, _device) = release_detector();
        let error = detector.score_frame(&[0.0; 511]).unwrap_err();
        assert_eq!(
            error,
            DetectorError::FrameLength {
                expected: 512,
                got: 511
            }
        );
    }
}
