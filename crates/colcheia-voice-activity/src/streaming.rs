//! The streaming detector: one probability per frame, with the frame-by-frame
//! context and recurrent state carried row by row at one fixed device extent
//! per invocation. The recording is padded to a whole number of frames plus
//! one full frame before it is scored, the reference library's rule, so the
//! probabilities cover the same frames the speech-windowing machine consumes.

use std::path::Path;

use burn::tensor::{DType, Device, Tensor, TensorData};

use crate::error::LoadError;
use crate::framing::{DetectorConfig, FramingConfig, WeightsFile};
use crate::loader::{load_network, load_network_from_bytes};
use crate::network::VoiceActivityNetwork;

pub use crate::error::DetectorError;

/// A streaming voice-activity detector.
///
/// [`score_recording`](Self::score_recording) frames a whole recording on the
/// host, then scores one row at a time with a fixed device shape: a frame is
/// prefixed with the trailing context samples of the previous frame's new
/// samples (zeros for the first), the recurrent cell state is carried from
/// frame to frame, and one speech probability is returned per frame with a
/// partial last frame zero-padded to a whole frame. Every call starts from
/// zero state, so a new recording never inherits the previous one's context or
/// state; [`context`](Self::context) reports the context the last call left.
#[derive(Debug)]
pub struct VoiceActivityDetector {
    network: VoiceActivityNetwork,
    framing: FramingConfig,
    weights_file: WeightsFile,
    device: Device,
    context: Vec<f32>,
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

    /// The context prefixed to the next frame: the trailing
    /// [`context_samples`](FramingConfig::context_samples) of the scoring's
    /// last complete frame, zeros for a recording shorter than one frame.
    pub fn context(&self) -> &[f32] {
        &self.context
    }

    /// Reset the context for a new recording.
    pub fn reset(&mut self) {
        self.context.fill(0.0);
    }

    /// Frame one recording on the host. Each row holds the trailing context
    /// samples of the previous frame followed by the current frame's new
    /// samples; the first row's context and any partial-frame tail are zero.
    /// A recording already at a whole-frame length gains the reference's extra
    /// zero frame. Rows are returned flattened, `frame_samples()` per row.
    fn framed_recording(&self, samples: &[f32]) -> Vec<f32> {
        let context_samples = self.framing.context_samples();
        let new_samples = self.framing.new_samples();
        let frame_samples = self.framing.frame_samples();
        let frames = if samples.is_empty() {
            0
        } else {
            (samples.len() + new_samples - samples.len() % new_samples) / new_samples
        };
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

    /// Score a whole recording from zero state.
    ///
    /// The recording is framed on the host as rows of the declared frame
    /// extent. Each row is uploaded alone as a `[1, frame_samples]` input: the
    /// encoder runs on that row, the recurrence takes one step carrying its
    /// state, the head produces the row's probability, and the probability is
    /// read back to the host before the next row. The number of invocations
    /// follows the frame count; no input's shape does. A partial last frame is
    /// zero-padded to a whole frame. An empty recording scores no frame and
    /// returns an empty vector.
    ///
    /// The path is backend-agnostic by construction: it composes the same
    /// tensor operations on the device the detector was built on, with no
    /// runtime match and no backend name. The runtimes it has been measured on
    /// are a record, not a gate.
    ///
    /// # Errors
    ///
    /// Returns [`DetectorError::Recurrent`] when the fused recurrent step fails
    /// after launching, and [`DetectorError::Tensor`] when the device refuses
    /// the input or the result.
    pub fn score_recording(&mut self, samples: &[f32]) -> Result<Vec<f32>, DetectorError> {
        self.reset();
        let framed = self.framed_recording(samples);
        if framed.is_empty() {
            return Ok(Vec::new());
        }
        let frame_samples = self.framing.frame_samples();
        let frames = framed.len() / frame_samples;
        let context_samples = self.framing.context_samples();
        // The context the next frame is prefixed with: the trailing context
        // samples of the last complete frame, which is the last row's context
        // field. For the reference's padded last row or a zero-padded tail that
        // field holds the recording's own samples, not the pad; it is zeros for
        // a recording shorter than one frame.
        let last_row = framed.len() - frame_samples;
        let trailing_context = framed[last_row..last_row + context_samples].to_vec();
        let mut state = None;
        let mut values = Vec::with_capacity(frames);
        for row in framed.chunks_exact(frame_samples) {
            let input = Tensor::<2>::from_data(
                TensorData::new(row.to_vec(), [1, frame_samples]),
                (&self.device, DType::F32),
            );
            let (probability, next_state) =
                self.network.forward(input, state.take()).map_err(|error| {
                    DetectorError::Recurrent {
                        message: error.to_string(),
                    }
                })?;
            let row_values = probability
                .reshape([1])
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|error| DetectorError::Tensor {
                    message: error.to_string(),
                })?;
            let value = *row_values.first().ok_or_else(|| DetectorError::Tensor {
                message: "the row set returned no probability".to_owned(),
            })?;
            values.push(value);
            state = Some(next_state);
        }
        self.context.copy_from_slice(&trailing_context);
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framing::DetectorConfig;
    use burn::nn::LstmState;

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

    /// The inputs a per-frame pass builds, one per frame, from the same
    /// samples: the running context, the new samples, and the zero-padded tail.
    /// A recording that is already a whole number of frames scores one extra
    /// zero frame, the reference library's padding.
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
        } else if !samples.is_empty() {
            let mut input = Vec::with_capacity(framing.frame_samples());
            input.extend_from_slice(&context);
            input.extend_from_slice(&vec![0.0; new_samples]);
            inputs.push(input);
        }
        inputs
    }

    /// Score one framed row through the network's single-row forward.
    ///
    /// The row is what a per-frame pass feeds the network: the context, the
    /// frame's new samples and any zero pad, as one row. The recurrence output
    /// is projected to one probability and the next state is returned.
    fn score_row(
        detector: &VoiceActivityDetector,
        row: Vec<f32>,
        state: Option<LstmState<2>>,
    ) -> (f32, LstmState<2>) {
        let input = Tensor::<2>::from_data(
            TensorData::new(row, [1, detector.framing.frame_samples()]),
            (&detector.device, DType::F32),
        );
        let (probability, next_state) = detector
            .network
            .forward(input, state)
            .expect("the single-row forward succeeds");
        let values = probability
            .reshape([1])
            .into_data()
            .try_to_vec::<f32>()
            .expect("the probability reads back");
        (values[0], next_state)
    }

    /// The probabilities a per-frame pass returns: one row per frame, scored
    /// with the state the previous row left.
    fn frame_by_frame_probabilities(detector: &VoiceActivityDetector, samples: &[f32]) -> Vec<f32> {
        let mut state = None;
        let mut probabilities = Vec::new();
        for row in frame_by_frame_inputs(detector, samples) {
            let (probability, next_state) = score_row(detector, row, state.take());
            probabilities.push(probability);
            state = Some(next_state);
        }
        probabilities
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
                    "{case}: row {index} is the input a per-frame pass builds"
                );
            }
        }
    }

    #[test]
    fn context_and_state_carry_across_frames() {
        let (mut one_call, _device) = release_detector();
        let (frame_by_frame, _device) = release_detector();
        let framing = one_call.framing();
        let samples = constructed_waveform(framing.new_samples() * 3, 7);

        assert!(
            frame_by_frame.context().iter().all(|value| *value == 0.0),
            "the first frame's context is zeros"
        );

        // Each frame is scored with the context the previous frame left: the
        // trailing samples of that frame's new samples.
        let inputs = frame_by_frame_inputs(&frame_by_frame, &samples);
        let context_samples = framing.context_samples();
        let new_samples = framing.new_samples();
        for (index, row) in inputs.iter().enumerate().skip(1) {
            let previous = &samples[(index - 1) * new_samples..index * new_samples];
            assert_eq!(
                &row[..context_samples],
                &previous[new_samples - context_samples..],
                "frame {index} carries the previous frame's trailing samples as its context"
            );
        }

        let in_one_call = one_call
            .score_recording(&samples)
            .expect("score the constructed recording");
        let stepped = frame_by_frame_probabilities(&frame_by_frame, &samples);

        assert_eq!(stepped.len(), in_one_call.len());
        for (index, (stepped_probability, called_probability)) in
            stepped.iter().zip(&in_one_call).enumerate()
        {
            assert_eq!(
                stepped_probability.to_bits(),
                called_probability.to_bits(),
                "frame {index}: frame-by-frame and one-call scoring agree exactly"
            );
        }
        assert_eq!(
            one_call.context(),
            &samples[samples.len() - framing.context_samples()..],
            "the whole-recording call leaves the recording's trailing context"
        );

        // The second frame scored with the state the first frame left must not
        // equal the same frame from zero state: the carried state reaches the
        // forward.
        let (_first, carried_state) = score_row(&frame_by_frame, inputs[0].clone(), None);
        let (carried, _) = score_row(&frame_by_frame, inputs[1].clone(), Some(carried_state));
        let (from_zero, _) = score_row(&frame_by_frame, inputs[1].clone(), None);
        assert_ne!(
            carried.to_bits(),
            from_zero.to_bits(),
            "the second frame's probability depends on the first frame's recurrent state"
        );
    }

    #[test]
    fn empty_recording_scores_no_device_rows_and_resets_context() {
        let (mut detector, _) = release_detector();
        let samples = constructed_waveform(detector.framing().new_samples() * 3 + 37, 16);
        detector
            .score_recording(&samples)
            .expect("score a non-empty recording");
        assert!(detector.context().iter().any(|value| *value != 0.0));

        let probabilities = detector
            .score_recording(&[])
            .expect("score the empty recording");
        assert!(probabilities.is_empty(), "empty input scores no rows");
        assert!(
            detector.context().iter().all(|value| *value == 0.0),
            "empty input resets the context"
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
        assert_eq!(first_probabilities.len(), 3);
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
        let (reference, _device) = release_detector();
        let framing = detector.framing();
        let full_frames = 2;
        let remainder = 100;
        let samples = constructed_waveform(framing.new_samples() * full_frames + remainder, 3);

        let probabilities = detector
            .score_recording(&samples)
            .expect("score the constructed recording");
        assert_eq!(probabilities.len(), full_frames + 1);

        let expected = frame_by_frame_probabilities(&reference, &samples);
        assert_eq!(expected.len(), full_frames + 1);
        assert_eq!(
            probabilities[full_frames].to_bits(),
            expected[full_frames].to_bits(),
            "the partial last frame is scored as a zero-padded whole frame"
        );
        let context_samples = framing.context_samples();
        assert_eq!(
            detector.context(),
            &samples[full_frames * framing.new_samples() - context_samples
                ..full_frames * framing.new_samples()],
            "the continuation context is the last complete frame's trailing samples"
        );
    }

    #[test]
    fn a_frame_count_follows_whole_frames_and_a_partial_tail() {
        let (mut detector, _device) = release_detector();
        let frame = detector.framing().new_samples();

        let empty = detector.score_recording(&[]).expect("score nothing");
        assert!(empty.is_empty());

        let whole = detector
            .score_recording(&vec![0.0; frame])
            .expect("score one exact frame");
        assert_eq!(
            whole.len(),
            2,
            "a whole number of frames scores one padded frame more"
        );

        let one_padded = detector
            .score_recording(&vec![0.0; frame - 1])
            .expect("score a partial frame");
        assert_eq!(one_padded.len(), 1);

        let two = detector
            .score_recording(&vec![0.0; frame + 1])
            .expect("score one frame and a one-sample tail");
        assert_eq!(two.len(), 2);
    }

    /// Every recording the serving endpoint accepts is scored into as many
    /// probabilities as the speech-windowing machine consumes: the recording
    /// padded to a whole number of frames plus one full frame, one probability
    /// per frame of the padded recording.
    ///
    /// The machine refuses a probability track of any other length
    /// (`FrameCountMismatch`), so a recording whose length is already a whole
    /// number of frames must still score the padded frame; without it the
    /// long-form pipeline leaves the score track one frame short and the
    /// request fails.
    #[test]
    fn a_recording_scores_one_probability_per_padded_frame() {
        let (mut detector, _device) = release_detector();
        let new_samples = detector.framing().new_samples();
        for samples in [8_000usize, 28_160, 46_400] {
            let probabilities = detector
                .score_recording(&vec![0.0; samples])
                .expect("score a short recording");
            let padded = samples + (new_samples - samples % new_samples);
            assert_eq!(
                probabilities.len(),
                padded / new_samples,
                "{samples} samples must score one probability per padded frame"
            );
        }
    }

    #[test]
    fn the_whole_recording_scores_as_frame_by_frame() {
        let (mut whole, _device) = release_detector();
        let (frame_by_frame, _device) = release_detector();
        let framing = whole.framing();
        let samples = constructed_waveform(framing.new_samples() * 4 + 137, 41);

        let probabilities = whole
            .score_recording(&samples)
            .expect("score the whole recording");
        let expected = frame_by_frame_probabilities(&frame_by_frame, &samples);

        assert_eq!(probabilities.len(), expected.len());
        for (index, (probability, expected_probability)) in
            probabilities.iter().zip(&expected).enumerate()
        {
            assert_eq!(
                probability.to_bits(),
                expected_probability.to_bits(),
                "frame {index}: the whole-recording call returns what a frame-by-frame pass returns"
            );
        }
    }
}
