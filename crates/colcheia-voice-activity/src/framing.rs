//! The per-file framing configuration the ported network runs with.
//!
//! One network serves both supported weights files. The file choice selects
//! the framing that file declares: the context samples prefixed to each frame,
//! the new samples a frame holds, the reflect pad's amount and side, and the
//! order the recurrent cell's fused gate rows stand in.

use std::fmt;

/// The weights file a detector loads.
///
/// The file itself is an operator-supplied input; the crate bundles none. The
/// default is the speed baseline's bundled file, the detector the measured
/// service runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WeightsFile {
    /// The speed baseline's bundled ONNX file: its graph's stored
    /// initializers, with the recurrent cell's fused bias split at load.
    #[default]
    BaselineOnnx,
    /// The detector release's safetensors file: fifteen stored tensors, the
    /// recurrent cell's input and recurrent biases stored separately.
    ReleaseSafetensors,
}

impl WeightsFile {
    /// The framing this file declares.
    pub const fn framing(self) -> FramingConfig {
        FramingConfig::for_file(self)
    }
}

impl fmt::Display for WeightsFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BaselineOnnx => f.write_str("the baseline ONNX file"),
            Self::ReleaseSafetensors => f.write_str("the release safetensors file"),
        }
    }
}

/// The order the four recurrent gate rows stand in inside a fused cell tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellRowOrder {
    /// Input, forget, candidate, output: the detector release's safetensors
    /// file.
    InputForgetCandidateOutput,
    /// Input, output, forget, candidate: the order the baseline graph's LSTM
    /// operator numbers its gates in.
    InputOutputForgetCandidate,
}

/// One gate of the recurrent cell, named for its role in the cell's equations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CellGate {
    Input,
    Forget,
    Candidate,
    Output,
}

impl CellGate {
    /// The gate's module field prefix: the ladder's `lstm.<name>_gate`.
    const fn module_name(self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::Forget => "forget",
            Self::Candidate => "cell",
            Self::Output => "output",
        }
    }
}

impl CellRowOrder {
    /// The gate each fused row block belongs to, in the file's row order.
    const fn gates(self) -> [CellGate; 4] {
        match self {
            Self::InputForgetCandidateOutput => [
                CellGate::Input,
                CellGate::Forget,
                CellGate::Candidate,
                CellGate::Output,
            ],
            Self::InputOutputForgetCandidate => [
                CellGate::Input,
                CellGate::Output,
                CellGate::Forget,
                CellGate::Candidate,
            ],
        }
    }

    /// The module path of one gate's fused row block.
    pub(crate) fn parameter_path(
        self,
        block: usize,
        transform: CellTransform,
        field: &'static str,
    ) -> String {
        let gate = self.gates()[block].module_name();
        let transform = transform.module_name();
        format!("lstm.{gate}_gate.{transform}_transform.{field}")
    }
}

/// Which of the cell's two affine transforms a fused row block feeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CellTransform {
    /// The transform applied to the frame's features.
    Input,
    /// The transform applied to the carried hidden state.
    Hidden,
}

impl CellTransform {
    const fn module_name(self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::Hidden => "hidden",
        }
    }
}

/// The side of the framed input the reflect pad is applied to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadSide {
    /// Pad before the framed input.
    Left,
    /// Pad after the framed input.
    Right,
}

/// The framing one weights file declares.
///
/// A frame is `context_samples + new_samples` samples; the reflect pad is
/// applied to the framed input's sample axis on the declared side; the
/// recurrent cell's fused rows stand in the declared gate order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FramingConfig {
    context_samples: usize,
    new_samples: usize,
    reflect_pad_samples: usize,
    reflect_pad_side: PadSide,
    cell_row_order: CellRowOrder,
}

impl FramingConfig {
    /// A framing with the given values.
    pub const fn new(
        context_samples: usize,
        new_samples: usize,
        reflect_pad_samples: usize,
        reflect_pad_side: PadSide,
        cell_row_order: CellRowOrder,
    ) -> Self {
        Self {
            context_samples,
            new_samples,
            reflect_pad_samples,
            reflect_pad_side,
            cell_row_order,
        }
    }

    /// The detector release's framing: 64 context samples, 512 new samples,
    /// a 64-sample reflect pad on the right, cell rows in input, forget,
    /// candidate, output order.
    pub const fn release() -> Self {
        Self::new(
            64,
            512,
            64,
            PadSide::Right,
            CellRowOrder::InputForgetCandidateOutput,
        )
    }

    /// The baseline file's declared framing: 64 context samples, 512 new
    /// samples, a 64-sample reflect pad on the right, cell rows in input,
    /// output, forget, candidate order.
    ///
    /// The numeric golden settles the pad: the file's per-frame
    /// probabilities reproduce the installed detector's dump under this
    /// right-side pad, and the 128-sample right candidate is bitwise
    /// identical to it because the extra reflected samples fall outside
    /// every spectral window. The candidates and their measured differences
    /// are recorded in the golden's provenance.
    pub const fn baseline() -> Self {
        Self::new(
            64,
            512,
            64,
            PadSide::Right,
            CellRowOrder::InputOutputForgetCandidate,
        )
    }

    /// The candidate framings the baseline file's numeric golden settles:
    /// the release's right 64-sample pad and a one-sided 128-sample reflect
    /// pad on either side.
    pub const fn baseline_candidates() -> [Self; 3] {
        [
            Self::baseline(),
            Self::new(
                64,
                512,
                128,
                PadSide::Left,
                CellRowOrder::InputOutputForgetCandidate,
            ),
            Self::new(
                64,
                512,
                128,
                PadSide::Right,
                CellRowOrder::InputOutputForgetCandidate,
            ),
        ]
    }

    /// The framing a weights file declares.
    pub const fn for_file(file: WeightsFile) -> Self {
        match file {
            WeightsFile::BaselineOnnx => Self::baseline(),
            WeightsFile::ReleaseSafetensors => Self::release(),
        }
    }

    /// The trailing context samples prefixed to each frame.
    pub const fn context_samples(&self) -> usize {
        self.context_samples
    }

    /// The new samples one frame holds.
    pub const fn new_samples(&self) -> usize {
        self.new_samples
    }

    /// The samples one framed input holds: the context plus the new samples.
    pub const fn frame_samples(&self) -> usize {
        self.context_samples + self.new_samples
    }

    /// The reflect pad's sample count.
    pub const fn reflect_pad_samples(&self) -> usize {
        self.reflect_pad_samples
    }

    /// The reflect pad's side.
    pub const fn reflect_pad_side(&self) -> PadSide {
        self.reflect_pad_side
    }

    /// The recurrent cell's fused row order.
    pub const fn cell_row_order(&self) -> CellRowOrder {
        self.cell_row_order
    }

    /// The framed input's sample count after the reflect pad.
    pub const fn padded_samples(&self) -> usize {
        self.frame_samples() + self.reflect_pad_samples
    }

    /// The padding pair applied to the sample axis.
    pub(crate) const fn sample_pad(&self) -> (usize, usize) {
        match self.reflect_pad_side {
            PadSide::Left => (self.reflect_pad_samples, 0),
            PadSide::Right => (0, self.reflect_pad_samples),
        }
    }
}

impl Default for FramingConfig {
    fn default() -> Self {
        Self::baseline()
    }
}

/// The detector's construction configuration.
///
/// One file choice selects the file's format and the framing that file
/// declares; the choice is one line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DetectorConfig {
    weights_file: WeightsFile,
    framing: FramingConfig,
}

impl DetectorConfig {
    /// The configuration for one weights file: that file and its declared
    /// framing, nothing else.
    pub const fn for_file(weights_file: WeightsFile) -> Self {
        Self {
            weights_file,
            framing: FramingConfig::for_file(weights_file),
        }
    }

    /// The same file with an explicitly chosen framing. The baseline file's
    /// numeric golden uses this to run each candidate framing.
    pub const fn with_framing(self, framing: FramingConfig) -> Self {
        Self {
            weights_file: self.weights_file,
            framing,
        }
    }

    /// The weights file this configuration selects.
    pub const fn weights_file(&self) -> WeightsFile {
        self.weights_file
    }

    /// The framing the detector runs with.
    pub const fn framing(&self) -> FramingConfig {
        self.framing
    }
}

impl Default for DetectorConfig {
    fn default() -> Self {
        Self::for_file(WeightsFile::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_file_is_the_baseline_and_the_choice_is_one_line() {
        let default = DetectorConfig::default();
        assert_eq!(default.weights_file(), WeightsFile::BaselineOnnx);
        assert_eq!(default.framing(), FramingConfig::baseline());

        let release = DetectorConfig::for_file(WeightsFile::ReleaseSafetensors);
        assert_eq!(release.weights_file(), WeightsFile::ReleaseSafetensors);
        assert_eq!(release.framing(), FramingConfig::release());

        // Selecting the other file changes the file and the framing that file
        // declares, and nothing else.
        assert_ne!(default.framing(), release.framing());
        assert_eq!(
            release.framing().cell_row_order(),
            CellRowOrder::InputForgetCandidateOutput
        );
        assert_eq!(
            default.framing().cell_row_order(),
            CellRowOrder::InputOutputForgetCandidate
        );
    }

    #[test]
    fn the_baseline_candidates_are_the_release_pad_and_a_one_sided_128_pad() {
        let candidates = FramingConfig::baseline_candidates();
        assert_eq!(candidates.len(), 3);
        assert_eq!(candidates[0], FramingConfig::baseline());
        assert_eq!(candidates[0].reflect_pad_samples(), 64);
        assert_eq!(candidates[0].reflect_pad_side(), PadSide::Right);
        assert_eq!(candidates[1].reflect_pad_samples(), 128);
        assert_eq!(candidates[1].reflect_pad_side(), PadSide::Left);
        assert_eq!(candidates[2].reflect_pad_samples(), 128);
        assert_eq!(candidates[2].reflect_pad_side(), PadSide::Right);
        for candidate in candidates {
            assert_eq!(
                candidate.cell_row_order(),
                CellRowOrder::InputOutputForgetCandidate
            );
            assert_eq!(candidate.context_samples(), 64);
            assert_eq!(candidate.new_samples(), 512);
            assert_eq!(candidate.frame_samples(), 576);
        }
    }

    #[test]
    fn the_release_framing_pads_640_samples_to_four_spectral_frames() {
        let framing = FramingConfig::release();
        assert_eq!(framing.frame_samples(), 576);
        assert_eq!(framing.padded_samples(), 640);
        assert_eq!(framing.sample_pad(), (0, 64));
        let candidate = FramingConfig::baseline_candidates()[1];
        assert_eq!(candidate.padded_samples(), 704);
        assert_eq!(candidate.sample_pad(), (128, 0));
    }

    #[test]
    fn the_gate_orders_name_the_gates_the_file_stores() {
        assert_eq!(
            CellRowOrder::InputForgetCandidateOutput.gates(),
            [
                CellGate::Input,
                CellGate::Forget,
                CellGate::Candidate,
                CellGate::Output
            ]
        );
        assert_eq!(
            CellRowOrder::InputOutputForgetCandidate.gates(),
            [
                CellGate::Input,
                CellGate::Output,
                CellGate::Forget,
                CellGate::Candidate
            ]
        );
        assert_eq!(
            CellRowOrder::InputOutputForgetCandidate.parameter_path(
                1,
                CellTransform::Hidden,
                "weight"
            ),
            "lstm.output_gate.hidden_transform.weight"
        );
        assert_eq!(
            CellRowOrder::InputForgetCandidateOutput.parameter_path(
                2,
                CellTransform::Input,
                "bias"
            ),
            "lstm.cell_gate.input_transform.bias"
        );
    }
}
