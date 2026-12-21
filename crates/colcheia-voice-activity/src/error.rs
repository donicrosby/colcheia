use crate::framing::WeightsFile;
use thiserror::Error;

/// An error a detector returns while scoring samples.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum DetectorError {
    /// The device refused the recording's tensor or the forward's result.
    #[error("the tensor layer refused the input: {message}")]
    Tensor {
        /// The failure the tensor layer reported.
        message: String,
    },
    /// The fused recurrent step could not allocate after a device launch.
    #[error("{message}")]
    Recurrent {
        /// The allocation failure reported by the tensor backend.
        message: String,
    },
}

/// An error the recurrent step returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum RecurrentError {
    /// A buffer allocation failed after the fused path launched its first step.
    #[error("the fused recurrent step could not allocate a buffer after launching")]
    StepAllocation,
    /// The fused path's input, state and weights are not all on one device.
    #[error("the fused recurrent step needs its input, state and weights on one device")]
    DeviceMismatch,
    /// The recurrent step does not accept batch-first LSTM modules.
    #[error(
        "the crate's recurrent step takes `[sequence, batch, input]`; the module is batch-first"
    )]
    BatchFirst,
    /// The recurrent step does not apply an LSTM cell clip.
    #[error("the crate's recurrent step does not apply the module's cell clip")]
    CellClip,
    /// The recurrent step does not compute coupled input and forget gates.
    #[error("the crate's recurrent step does not compute the module's coupled input-forget gate")]
    CoupledInputForget,
    /// The recurrent step does not process reversed sequences.
    #[error("the crate's recurrent step does not process the module's reversed sequence")]
    Reversed,
    /// An uncoupled LSTM module must carry a forget gate.
    #[error("an uncoupled LSTM has no forget gate")]
    MissingForgetGate,
}

/// A weights-file load error.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum LoadError {
    /// The weights file could not be read.
    #[error("the weights file could not be read: {message}")]
    Io {
        /// The failure the file system reported.
        message: String,
    },
    /// The file's header is not the layout the file choice expects.
    #[error("{weights_file}'s header is unusable: {message}")]
    Header {
        /// The file whose header was read.
        weights_file: WeightsFile,
        /// The failure the header reader reported.
        message: String,
    },
    /// A source tensor the file's layout requires is absent.
    #[error("{weights_file} holds no tensor named {name}")]
    MissingSourceTensor {
        /// The file's layout.
        weights_file: WeightsFile,
        /// The source tensor's name.
        name: String,
    },
    /// A source tensor the file's layout does not name.
    #[error("{weights_file} names the tensor {name}, which its layout does not know")]
    UnknownSourceTensor {
        /// The file's layout.
        weights_file: WeightsFile,
        /// The source tensor's name.
        name: String,
    },
    /// A source tensor appears more than once.
    #[error("{weights_file} names the tensor {name} twice")]
    DuplicateSourceTensor {
        /// The file's layout.
        weights_file: WeightsFile,
        /// The source tensor's name.
        name: String,
    },
    /// A source tensor's dtype is not the layout's.
    #[error("{weights_file}'s tensor {name} is {found}, but the layout declares {expected}")]
    SourceDType {
        /// The file's layout.
        weights_file: WeightsFile,
        /// The source tensor's name.
        name: String,
        /// The dtype the layout declares.
        expected: &'static str,
        /// The dtype the file declares.
        found: String,
    },
    /// A source tensor's shape is not the layout's.
    #[error(
        "{weights_file}'s tensor {name} has shape {found:?}, but the layout declares {expected:?}"
    )]
    SourceShape {
        /// The file's layout.
        weights_file: WeightsFile,
        /// The source tensor's name.
        name: String,
        /// The shape the layout declares.
        expected: Vec<usize>,
        /// The shape the file declares.
        found: Vec<usize>,
    },
    /// Two source tensors land on one module parameter.
    #[error("the tensors {first} and {second} both land on the parameter {path}")]
    DuplicateParameter {
        /// The module parameter's path.
        path: String,
        /// The first source tensor that lands there.
        first: String,
        /// The second source tensor that lands there.
        second: String,
    },
    /// A source tensor lands on a module parameter the network does not have.
    #[error("{weights_file}'s tensor {name} lands on the parameter {parameter}, which the network does not have")]
    UnfilledSourceTensor {
        /// The file's layout.
        weights_file: WeightsFile,
        /// The source tensor's name.
        name: String,
        /// The module parameter the layout expects.
        parameter: String,
    },
    /// A module parameter has no source tensor.
    #[error("the network parameter {path} with shape {shape:?} has no source tensor")]
    MissingParameter {
        /// The module parameter's path.
        path: String,
        /// The parameter's shape.
        shape: Vec<usize>,
    },
    /// A module parameter's shape differs from its source tensor's image.
    #[error("the network parameter {path} has shape {expected:?}, but its source tensor's image has {found:?}")]
    ParameterShape {
        /// The module parameter's path.
        path: String,
        /// The shape the module declares.
        expected: Vec<usize>,
        /// The shape the source tensor's image would carry.
        found: Vec<usize>,
    },
    /// A module parameter's dtype is not F32.
    #[error("the network parameter {path} is {found}, but the loader writes {expected}")]
    ParameterDType {
        /// The module parameter's path.
        path: String,
        /// The dtype the loader writes.
        expected: &'static str,
        /// The dtype the module carries.
        found: String,
    },
    /// A tensor payload could not be read after the key proof.
    #[error("{weights_file}'s payload could not be read: {message}")]
    Payload {
        /// The file whose payload failed.
        weights_file: WeightsFile,
        /// The failure the payload reader reported.
        message: String,
    },
    /// The parser rejected malformed weights-file data.
    #[error("{weights_file}'s header is unusable: {failure}")]
    MalformedWeights {
        /// The logical file whose contents were malformed.
        weights_file: WeightsFile,
        /// The typed parser failure.
        failure: ParseFailure,
    },
    /// A packed ONNX float payload has a width other than four bytes per value.
    #[error("{weights_file}'s payload could not be read: packed float_data holds {bytes} bytes, not a multiple of four")]
    PackedFloatWidth {
        /// The weights file whose payload was malformed.
        weights_file: WeightsFile,
        /// The payload width in bytes.
        bytes: usize,
    },
    /// The framework refused to apply the proven tensor set.
    #[error("the framework refused the proven tensor set: {message}")]
    Apply {
        /// The application result's failure summary.
        message: String,
    },
}

/// A malformed source-file representation found while parsing weights.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ParseFailure {
    /// A structural protobuf field or header is invalid.
    #[error("malformed header")]
    Header,
    /// A tensor initializer's metadata is invalid.
    #[error("malformed tensor info")]
    TensorInfo,
    /// A payload offset or length is outside the input.
    #[error("invalid offset")]
    Offset,
    /// I/O failed while reading a generic reader.
    #[error("input could not be read: {kind:?}")]
    Io { kind: std::io::ErrorKind },
}

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub(crate) enum LoadParseError {
    /// A malformed input, mapped to a path-free parser failure.
    #[error("{0}")]
    Malformed(#[from] ParseFailure),
    /// An ONNX payload does not hold whole little-endian float32 values.
    #[error("packed float_data holds {bytes} bytes, not a multiple of four")]
    PackedFloatWidth {
        /// The payload width in bytes.
        bytes: usize,
    },
}

impl From<LoadParseError> for LoadError {
    fn from(error: LoadParseError) -> Self {
        match error {
            LoadParseError::Malformed(failure) => Self::MalformedWeights {
                weights_file: WeightsFile::BaselineOnnx,
                failure,
            },
            LoadParseError::PackedFloatWidth { bytes } => Self::PackedFloatWidth {
                weights_file: WeightsFile::BaselineOnnx,
                bytes,
            },
        }
    }
}
