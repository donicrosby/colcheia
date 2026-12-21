//! The bidirectional key-equality proof and the parameter image of a weights file.
//!
//! A file's layout is a fixed list of source tensors, each with the module
//! parameters its data lands on. The proof runs on headers alone: every source
//! tensor is checked against its declared dtype and shape, every parameter is
//! the image of exactly one source tensor (a fused cell tensor's gate blocks
//! count as separate images), and a missing, renamed or duplicated key is
//! refused before any payload is read.

use std::collections::{BTreeMap, BTreeSet};

use burn::tensor::DType;
use burn_store::burn_pack::{Bytes, DType as PackDType, Tensor as PackTensor};

use crate::framing::{CellTransform, FramingConfig, WeightsFile};
use crate::network::ParameterCensusEntry;

use super::{KeyProof, LoadError};

/// The dtypes the two files' tensors use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SourceDType {
    /// 32-bit floating point.
    F32,
    /// 64-bit floating point.
    F64,
    /// 16-bit floating point.
    F16,
    /// 64-bit signed integer.
    I64,
    /// 32-bit signed integer.
    I32,
    /// 8-bit unsigned integer.
    U8,
    /// Boolean.
    Bool,
}

impl SourceDType {
    /// The dtype's name, as an error message states it.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F64 => "F64",
            Self::F16 => "F16",
            Self::I64 => "I64",
            Self::I32 => "I32",
            Self::U8 => "U8",
            Self::Bool => "Bool",
        }
    }

    /// The dtype's element width in bytes.
    pub(crate) const fn bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F64 | Self::I64 => 8,
            Self::F16 => 2,
            Self::U8 | Self::Bool => 1,
        }
    }

    /// Map a safetensors dtype string.
    pub(crate) fn from_safetensors(name: &str) -> Result<Self, String> {
        match name {
            "F32" => Ok(Self::F32),
            "F64" => Ok(Self::F64),
            "F16" => Ok(Self::F16),
            "I64" => Ok(Self::I64),
            "I32" => Ok(Self::I32),
            "U8" => Ok(Self::U8),
            "BOOL" | "Bool" => Ok(Self::Bool),
            other => Err(format!("the safetensors dtype {other} is not supported")),
        }
    }

    /// Map an ONNX `TensorProto.data_type` code.
    pub(crate) fn from_onnx(code: i64) -> Result<Self, String> {
        match code {
            1 => Ok(Self::F32),
            11 => Ok(Self::F64),
            10 => Ok(Self::F16),
            7 => Ok(Self::I64),
            6 => Ok(Self::I32),
            2 => Ok(Self::U8),
            9 => Ok(Self::Bool),
            other => Err(format!("the ONNX data_type {other} is not supported")),
        }
    }

    /// The dtype's ONNX `TensorProto.data_type` code.
    #[cfg(test)]
    pub(crate) const fn onnx_code(self) -> u64 {
        match self {
            Self::F32 => 1,
            Self::F64 => 11,
            Self::F16 => 10,
            Self::I64 => 7,
            Self::I32 => 6,
            Self::U8 => 2,
            Self::Bool => 9,
        }
    }
}

/// One source tensor's header metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SourceTensor {
    /// The tensor's name in the file.
    pub(crate) name: String,
    /// The dtype the file declares.
    pub(crate) dtype: SourceDType,
    /// The shape the file declares.
    pub(crate) shape: Vec<usize>,
}

/// The source tensors a file's header declares.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SourceInventory {
    /// Every source tensor, in file order.
    pub(crate) tensors: Vec<SourceTensor>,
}

/// A parameter tensor's layout in one weights file.
pub(crate) struct SourceSpec {
    /// The tensor's name in the file.
    pub(crate) name: &'static str,
    /// The dtype the file declares.
    pub(crate) dtype: SourceDType,
    /// The shape the file declares.
    pub(crate) shape: &'static [usize],
    /// Where the tensor's data lands.
    rule: SourceRule,
}

/// A graph constant the baseline graph declares beside its parameters.
pub(crate) struct ConstantSpec {
    pub(crate) name: &'static str,
    pub(crate) dtype: SourceDType,
    pub(crate) shape: &'static [usize],
}

/// Where one source tensor's data lands.
#[derive(Clone, Copy)]
enum SourceRule {
    /// One tensor stores exactly one module parameter.
    Whole { target: &'static str },
    /// One fused tensor stores four gates' weight rows, in the file's row order.
    CellWeights {
        transform: CellTransform,
        rows: usize,
        columns: usize,
    },
    /// One fused tensor stores four gates' input or recurrent biases.
    CellBiases {
        transform: CellTransform,
        rows: usize,
    },
    /// The baseline's fused bias stores the input and recurrent halves in one row.
    FusedCellBiases { rows: usize },
}

/// One module parameter's image in a weights file.
struct Destination {
    /// The module parameter's path.
    path: String,
    /// The module parameter's shape.
    shape: Vec<usize>,
    /// The source tensor the data comes from.
    source: &'static str,
    /// How the source payload is sliced for this parameter.
    slice: DestinationSlice,
}

/// How a source payload is cut for one destination.
enum DestinationSlice {
    /// The whole payload.
    Whole,
    /// A block of rows from a fused cell weight.
    Rows {
        first_element: usize,
        rows: usize,
        columns: usize,
    },
    /// A run of elements from a fused cell bias.
    Elements { first_element: usize, len: usize },
}

const SPECTRAL_SHAPE: &[usize] = &[258, 1, 256];
const CONV1_WEIGHT: &[usize] = &[128, 129, 3];
const CONV2_WEIGHT: &[usize] = &[64, 128, 3];
const CONV3_WEIGHT: &[usize] = &[64, 64, 3];
const CONV4_WEIGHT: &[usize] = &[128, 64, 3];
const FINAL_WEIGHT: &[usize] = &[1, 128, 1];
const CELL_WEIGHT: &[usize] = &[512, 128];
const CELL_WEIGHT_DIRECTED: &[usize] = &[1, 512, 128];
const CELL_BIAS: &[usize] = &[512];
const CELL_BIAS_FUSED: &[usize] = &[1, 1024];
const CELL_ROWS: usize = 128;
const CELL_COLUMNS: usize = 128;

const STFT_CONV_WEIGHT: &str = "stft_conv.weight";
const CONV1_WEIGHT_NAME: &str = "conv1.weight";
const CONV1_BIAS_NAME: &str = "conv1.bias";
const CONV2_WEIGHT_NAME: &str = "conv2.weight";
const CONV2_BIAS_NAME: &str = "conv2.bias";
const CONV3_WEIGHT_NAME: &str = "conv3.weight";
const CONV3_BIAS_NAME: &str = "conv3.bias";
const CONV4_WEIGHT_NAME: &str = "conv4.weight";
const CONV4_BIAS_NAME: &str = "conv4.bias";
const LSTM_CELL_WEIGHT_IH: &str = "lstm_cell.weight_ih";
const LSTM_CELL_WEIGHT_HH: &str = "lstm_cell.weight_hh";
const LSTM_CELL_BIAS_IH: &str = "lstm_cell.bias_ih";
const LSTM_CELL_BIAS_HH: &str = "lstm_cell.bias_hh";
const FINAL_CONV_WEIGHT: &str = "final_conv.weight";
const FINAL_CONV_BIAS: &str = "final_conv.bias";

const ONNX_FORWARD_BASIS_BUFFER: &str = "encoder.feature_extractor.forward_basis_buffer";
const ONNX_CONV0_WEIGHT: &str = "encoder.conv_layers.0.weight";
const ONNX_CONV0_BIAS: &str = "encoder.conv_layers.0.bias";
const ONNX_CONV1_WEIGHT: &str = "encoder.conv_layers.1.weight";
const ONNX_CONV1_BIAS: &str = "encoder.conv_layers.1.bias";
const ONNX_CONV2_WEIGHT: &str = "encoder.conv_layers.2.weight";
const ONNX_CONV2_BIAS: &str = "encoder.conv_layers.2.bias";
const ONNX_CONV3_WEIGHT: &str = "encoder.conv_layers.3.weight";
const ONNX_CONV3_BIAS: &str = "encoder.conv_layers.3.bias";
const ONNX_LSTM_209: &str = "onnx::LSTM_209";
const ONNX_LSTM_210: &str = "onnx::LSTM_210";
const ONNX_LSTM_211: &str = "onnx::LSTM_211";
const ONNX_DECODER_CONV_WEIGHT: &str = "decoder.conv1d.weight";
const ONNX_DECODER_CONV_BIAS: &str = "decoder.conv1d.bias";

const ONNX_PADDING_CONSTANT_4: &str = "/encoder/feature_extractor/padding/Constant_4_output_0";
const ONNX_FEATURE_CONSTANT: &str = "/encoder/feature_extractor/Constant_output_0";
const ONNX_FEATURE_CONSTANT_17: &str = "/encoder/feature_extractor/Constant_17_output_0";
const ONNX_PADDING_RESHAPE_CONSTANT: &str = "/encoder/feature_extractor/padding/Reshape_1_output_0";
const ONNX_V_142: &str = "_v_142";
const ONNX_V_143: &str = "_v_143";
const ONNX_V_144: &str = "_v_144";
const ONNX_V_145: &str = "_v_145";
const ONNX_V_147: &str = "_v_147";
const ONNX_V_148: &str = "_v_148";

const WEIGHT_PARAMETER: &str = "weight";
const BIAS_PARAMETER: &str = "bias";

/// The release safetensors file's fifteen parameter tensors.
const RELEASE_PARAMETERS: &[SourceSpec] = &[
    SourceSpec {
        name: STFT_CONV_WEIGHT,
        dtype: SourceDType::F32,
        shape: SPECTRAL_SHAPE,
        rule: SourceRule::Whole {
            target: STFT_CONV_WEIGHT,
        },
    },
    SourceSpec {
        name: CONV1_WEIGHT_NAME,
        dtype: SourceDType::F32,
        shape: CONV1_WEIGHT,
        rule: SourceRule::Whole {
            target: CONV1_WEIGHT_NAME,
        },
    },
    SourceSpec {
        name: CONV1_BIAS_NAME,
        dtype: SourceDType::F32,
        shape: &[128],
        rule: SourceRule::Whole {
            target: CONV1_BIAS_NAME,
        },
    },
    SourceSpec {
        name: CONV2_WEIGHT_NAME,
        dtype: SourceDType::F32,
        shape: CONV2_WEIGHT,
        rule: SourceRule::Whole {
            target: CONV2_WEIGHT_NAME,
        },
    },
    SourceSpec {
        name: CONV2_BIAS_NAME,
        dtype: SourceDType::F32,
        shape: &[64],
        rule: SourceRule::Whole {
            target: CONV2_BIAS_NAME,
        },
    },
    SourceSpec {
        name: CONV3_WEIGHT_NAME,
        dtype: SourceDType::F32,
        shape: CONV3_WEIGHT,
        rule: SourceRule::Whole {
            target: CONV3_WEIGHT_NAME,
        },
    },
    SourceSpec {
        name: CONV3_BIAS_NAME,
        dtype: SourceDType::F32,
        shape: &[64],
        rule: SourceRule::Whole {
            target: CONV3_BIAS_NAME,
        },
    },
    SourceSpec {
        name: CONV4_WEIGHT_NAME,
        dtype: SourceDType::F32,
        shape: CONV4_WEIGHT,
        rule: SourceRule::Whole {
            target: CONV4_WEIGHT_NAME,
        },
    },
    SourceSpec {
        name: CONV4_BIAS_NAME,
        dtype: SourceDType::F32,
        shape: &[128],
        rule: SourceRule::Whole {
            target: CONV4_BIAS_NAME,
        },
    },
    SourceSpec {
        name: LSTM_CELL_WEIGHT_IH,
        dtype: SourceDType::F32,
        shape: CELL_WEIGHT,
        rule: SourceRule::CellWeights {
            transform: CellTransform::Input,
            rows: CELL_ROWS,
            columns: CELL_COLUMNS,
        },
    },
    SourceSpec {
        name: LSTM_CELL_WEIGHT_HH,
        dtype: SourceDType::F32,
        shape: CELL_WEIGHT,
        rule: SourceRule::CellWeights {
            transform: CellTransform::Hidden,
            rows: CELL_ROWS,
            columns: CELL_COLUMNS,
        },
    },
    SourceSpec {
        name: LSTM_CELL_BIAS_IH,
        dtype: SourceDType::F32,
        shape: CELL_BIAS,
        rule: SourceRule::CellBiases {
            transform: CellTransform::Input,
            rows: CELL_ROWS,
        },
    },
    SourceSpec {
        name: LSTM_CELL_BIAS_HH,
        dtype: SourceDType::F32,
        shape: CELL_BIAS,
        rule: SourceRule::CellBiases {
            transform: CellTransform::Hidden,
            rows: CELL_ROWS,
        },
    },
    SourceSpec {
        name: FINAL_CONV_WEIGHT,
        dtype: SourceDType::F32,
        shape: FINAL_WEIGHT,
        rule: SourceRule::Whole {
            target: FINAL_CONV_WEIGHT,
        },
    },
    SourceSpec {
        name: FINAL_CONV_BIAS,
        dtype: SourceDType::F32,
        shape: &[1],
        rule: SourceRule::Whole {
            target: FINAL_CONV_BIAS,
        },
    },
];

/// The baseline ONNX file's fourteen parameter initializers.
const BASELINE_PARAMETERS: &[SourceSpec] = &[
    SourceSpec {
        name: ONNX_FORWARD_BASIS_BUFFER,
        dtype: SourceDType::F32,
        shape: SPECTRAL_SHAPE,
        rule: SourceRule::Whole {
            target: STFT_CONV_WEIGHT,
        },
    },
    SourceSpec {
        name: ONNX_CONV0_WEIGHT,
        dtype: SourceDType::F32,
        shape: CONV1_WEIGHT,
        rule: SourceRule::Whole {
            target: CONV1_WEIGHT_NAME,
        },
    },
    SourceSpec {
        name: ONNX_CONV0_BIAS,
        dtype: SourceDType::F32,
        shape: &[128],
        rule: SourceRule::Whole {
            target: CONV1_BIAS_NAME,
        },
    },
    SourceSpec {
        name: ONNX_CONV1_WEIGHT,
        dtype: SourceDType::F32,
        shape: CONV2_WEIGHT,
        rule: SourceRule::Whole {
            target: CONV2_WEIGHT_NAME,
        },
    },
    SourceSpec {
        name: ONNX_CONV1_BIAS,
        dtype: SourceDType::F32,
        shape: &[64],
        rule: SourceRule::Whole {
            target: CONV2_BIAS_NAME,
        },
    },
    SourceSpec {
        name: ONNX_CONV2_WEIGHT,
        dtype: SourceDType::F32,
        shape: CONV3_WEIGHT,
        rule: SourceRule::Whole {
            target: CONV3_WEIGHT_NAME,
        },
    },
    SourceSpec {
        name: ONNX_CONV2_BIAS,
        dtype: SourceDType::F32,
        shape: &[64],
        rule: SourceRule::Whole {
            target: CONV3_BIAS_NAME,
        },
    },
    SourceSpec {
        name: ONNX_CONV3_WEIGHT,
        dtype: SourceDType::F32,
        shape: CONV4_WEIGHT,
        rule: SourceRule::Whole {
            target: CONV4_WEIGHT_NAME,
        },
    },
    SourceSpec {
        name: ONNX_CONV3_BIAS,
        dtype: SourceDType::F32,
        shape: &[128],
        rule: SourceRule::Whole {
            target: CONV4_BIAS_NAME,
        },
    },
    SourceSpec {
        name: ONNX_LSTM_209,
        dtype: SourceDType::F32,
        shape: CELL_WEIGHT_DIRECTED,
        rule: SourceRule::CellWeights {
            transform: CellTransform::Input,
            rows: CELL_ROWS,
            columns: CELL_COLUMNS,
        },
    },
    SourceSpec {
        name: ONNX_LSTM_210,
        dtype: SourceDType::F32,
        shape: CELL_WEIGHT_DIRECTED,
        rule: SourceRule::CellWeights {
            transform: CellTransform::Hidden,
            rows: CELL_ROWS,
            columns: CELL_COLUMNS,
        },
    },
    SourceSpec {
        name: ONNX_LSTM_211,
        dtype: SourceDType::F32,
        shape: CELL_BIAS_FUSED,
        rule: SourceRule::FusedCellBiases { rows: CELL_ROWS },
    },
    SourceSpec {
        name: ONNX_DECODER_CONV_WEIGHT,
        dtype: SourceDType::F32,
        shape: FINAL_WEIGHT,
        rule: SourceRule::Whole {
            target: FINAL_CONV_WEIGHT,
        },
    },
    SourceSpec {
        name: ONNX_DECODER_CONV_BIAS,
        dtype: SourceDType::F32,
        shape: &[1],
        rule: SourceRule::Whole {
            target: FINAL_CONV_BIAS,
        },
    },
];

/// The baseline graph's ten non-parameter constants.
const BASELINE_CONSTANTS: &[ConstantSpec] = &[
    ConstantSpec {
        name: ONNX_PADDING_CONSTANT_4,
        dtype: SourceDType::I64,
        shape: &[1],
    },
    ConstantSpec {
        name: ONNX_FEATURE_CONSTANT,
        dtype: SourceDType::I64,
        shape: &[1],
    },
    ConstantSpec {
        name: ONNX_FEATURE_CONSTANT_17,
        dtype: SourceDType::F32,
        shape: &[],
    },
    ConstantSpec {
        name: ONNX_PADDING_RESHAPE_CONSTANT,
        dtype: SourceDType::I64,
        shape: &[4],
    },
    ConstantSpec {
        name: ONNX_V_142,
        dtype: SourceDType::I64,
        shape: &[2],
    },
    ConstantSpec {
        name: ONNX_V_143,
        dtype: SourceDType::I64,
        shape: &[2],
    },
    ConstantSpec {
        name: ONNX_V_144,
        dtype: SourceDType::I64,
        shape: &[2],
    },
    ConstantSpec {
        name: ONNX_V_145,
        dtype: SourceDType::I64,
        shape: &[2],
    },
    ConstantSpec {
        name: ONNX_V_147,
        dtype: SourceDType::I64,
        shape: &[2],
    },
    ConstantSpec {
        name: ONNX_V_148,
        dtype: SourceDType::I64,
        shape: &[2],
    },
];

/// The parameter tensors the file's layout expects.
pub(crate) fn parameter_specs(file: WeightsFile) -> &'static [SourceSpec] {
    match file {
        WeightsFile::BaselineOnnx => BASELINE_PARAMETERS,
        WeightsFile::ReleaseSafetensors => RELEASE_PARAMETERS,
    }
}

pub(crate) fn constant_specs(file: WeightsFile) -> &'static [ConstantSpec] {
    match file {
        WeightsFile::BaselineOnnx => BASELINE_CONSTANTS,
        WeightsFile::ReleaseSafetensors => &[],
    }
}

/// Run the bidirectional key-equality proof on a file's header inventory.
///
/// # Errors
///
/// Returns the first missed, unexpected, duplicated or mismatched key, and
/// any module parameter no source tensor fills.
pub(crate) fn prove(
    inventory: &SourceInventory,
    census: &[ParameterCensusEntry],
    file: WeightsFile,
    framing: FramingConfig,
) -> Result<KeyProof, LoadError> {
    let parameters = parameter_specs(file);
    let constants = constant_specs(file);
    let expected_parameters: BTreeMap<&str, &SourceSpec> =
        parameters.iter().map(|spec| (spec.name, spec)).collect();
    let expected_constants: BTreeMap<&str, &ConstantSpec> =
        constants.iter().map(|spec| (spec.name, spec)).collect();

    let mut seen = BTreeSet::new();
    for tensor in &inventory.tensors {
        if !seen.insert(tensor.name.clone()) {
            return Err(LoadError::DuplicateSourceTensor {
                weights_file: file,
                name: tensor.name.clone(),
            });
        }
        if let Some(spec) = expected_parameters.get(tensor.name.as_str()) {
            if tensor.dtype != spec.dtype {
                return Err(LoadError::SourceDType {
                    weights_file: file,
                    name: tensor.name.clone(),
                    expected: spec.dtype.name(),
                    found: tensor.dtype.name().to_owned(),
                });
            }
            if tensor.shape != spec.shape {
                return Err(LoadError::SourceShape {
                    weights_file: file,
                    name: tensor.name.clone(),
                    expected: spec.shape.to_vec(),
                    found: tensor.shape.clone(),
                });
            }
        } else if let Some(spec) = expected_constants.get(tensor.name.as_str()) {
            if tensor.dtype != spec.dtype {
                return Err(LoadError::SourceDType {
                    weights_file: file,
                    name: tensor.name.clone(),
                    expected: spec.dtype.name(),
                    found: tensor.dtype.name().to_owned(),
                });
            }
            if tensor.shape != spec.shape {
                return Err(LoadError::SourceShape {
                    weights_file: file,
                    name: tensor.name.clone(),
                    expected: spec.shape.to_vec(),
                    found: tensor.shape.clone(),
                });
            }
        } else {
            return Err(LoadError::UnknownSourceTensor {
                weights_file: file,
                name: tensor.name.clone(),
            });
        }
    }

    for spec in parameters {
        if !seen.contains(spec.name) {
            return Err(LoadError::MissingSourceTensor {
                weights_file: file,
                name: spec.name.to_owned(),
            });
        }
    }
    for spec in constants {
        if !seen.contains(spec.name) {
            return Err(LoadError::MissingSourceTensor {
                weights_file: file,
                name: spec.name.to_owned(),
            });
        }
    }

    let mut destinations: BTreeMap<String, Destination> = BTreeMap::new();
    for spec in parameters {
        for destination in destinations_for(spec, framing) {
            if let Some(first) = destinations.insert(destination.path.clone(), destination) {
                return Err(LoadError::DuplicateParameter {
                    path: first.path,
                    first: first.source.to_owned(),
                    second: spec.name.to_owned(),
                });
            }
        }
    }

    let census_by_path: BTreeMap<&str, &ParameterCensusEntry> = census
        .iter()
        .map(|entry| (entry.path.as_str(), entry))
        .collect();
    for destination in destinations.values() {
        let Some(entry) = census_by_path.get(destination.path.as_str()) else {
            return Err(LoadError::UnfilledSourceTensor {
                weights_file: file,
                name: destination.source.to_owned(),
                parameter: destination.path.clone(),
            });
        };
        if entry.dtype != DType::F32 {
            return Err(LoadError::ParameterDType {
                path: destination.path.clone(),
                expected: "F32",
                found: format!("{:?}", entry.dtype),
            });
        }
        if entry.shape != destination.shape {
            return Err(LoadError::ParameterShape {
                path: destination.path.clone(),
                expected: entry.shape.clone(),
                found: destination.shape.clone(),
            });
        }
    }
    for entry in census {
        if !destinations.contains_key(entry.path.as_str()) {
            return Err(LoadError::MissingParameter {
                path: entry.path.clone(),
                shape: entry.shape.clone(),
            });
        }
    }

    Ok(KeyProof {
        weights_file: file,
        source_tensors: parameters.len(),
        graph_constants: constants.len(),
        module_parameters: census.len(),
        destinations: destinations.len(),
    })
}

/// Cut a file's parameter payloads into the module's parameter tensors.
///
/// The key proof has already run on the header, so this reads payload bytes
/// only.
///
/// # Errors
///
/// Returns an error when a payload is absent, its byte length disagrees with
/// its declared shape and dtype, or a fused tensor's block runs past it.
pub(crate) fn parameter_tensors(
    payloads: &BTreeMap<String, Vec<u8>>,
    file: WeightsFile,
    framing: FramingConfig,
) -> Result<Vec<PackTensor>, LoadError> {
    let mut tensors = Vec::new();
    for spec in parameter_specs(file) {
        let payload = payloads
            .get(spec.name)
            .ok_or_else(|| payload_error(file, spec.name, "has no payload"))?;
        let expected = numel(spec.shape) * spec.dtype.bytes();
        if payload.len() != expected {
            return Err(payload_error(
                file,
                spec.name,
                &format!(
                    "holds {} payload bytes, but its {} shape with {} needs {expected}",
                    payload.len(),
                    format_shape(spec.shape),
                    spec.dtype.name()
                ),
            ));
        }
        for destination in destinations_for(spec, framing) {
            let (bytes, shape) = match destination.slice {
                DestinationSlice::Whole => (payload.clone(), spec.shape.to_vec()),
                DestinationSlice::Rows {
                    first_element,
                    rows,
                    columns,
                } => {
                    let len = rows * columns;
                    let start = first_element * spec.dtype.bytes();
                    let end = (first_element + len) * spec.dtype.bytes();
                    let bytes = payload.get(start..end).ok_or_else(|| {
                        payload_error(file, spec.name, "is shorter than its fused row block")
                    })?;
                    (bytes.to_vec(), vec![rows, columns])
                }
                DestinationSlice::Elements { first_element, len } => {
                    let start = first_element * spec.dtype.bytes();
                    let end = (first_element + len) * spec.dtype.bytes();
                    let bytes = payload.get(start..end).ok_or_else(|| {
                        payload_error(file, spec.name, "is shorter than its fused bias block")
                    })?;
                    (bytes.to_vec(), vec![len])
                }
            };
            tensors.push(PackTensor::new(
                destination.path,
                PackDType::F32,
                shape,
                None,
                Bytes::from_bytes_vec(bytes),
            ));
        }
    }
    tensors.sort_by(|left, right| left.name.cmp(&right.name));
    Ok(tensors)
}

/// The module parameter images one source tensor lands on.
fn destinations_for(spec: &SourceSpec, framing: FramingConfig) -> Vec<Destination> {
    let order = framing.cell_row_order();
    match spec.rule {
        SourceRule::Whole { target } => vec![Destination {
            path: target.to_owned(),
            shape: spec.shape.to_vec(),
            source: spec.name,
            slice: DestinationSlice::Whole,
        }],
        SourceRule::CellWeights {
            transform,
            rows,
            columns,
        } => (0..4)
            .map(|block| Destination {
                path: order.parameter_path(block, transform, WEIGHT_PARAMETER),
                shape: vec![columns, rows],
                source: spec.name,
                slice: DestinationSlice::Rows {
                    first_element: block * rows * columns,
                    rows,
                    columns,
                },
            })
            .collect(),
        SourceRule::CellBiases { transform, rows } => (0..4)
            .map(|block| Destination {
                path: order.parameter_path(block, transform, BIAS_PARAMETER),
                shape: vec![rows],
                source: spec.name,
                slice: DestinationSlice::Elements {
                    first_element: block * rows,
                    len: rows,
                },
            })
            .collect(),
        SourceRule::FusedCellBiases { rows } => {
            let mut destinations = Vec::with_capacity(8);
            for (half, transform) in [(0, CellTransform::Input), (4 * rows, CellTransform::Hidden)]
            {
                for block in 0..4 {
                    destinations.push(Destination {
                        path: order.parameter_path(block, transform, BIAS_PARAMETER),
                        shape: vec![rows],
                        source: spec.name,
                        slice: DestinationSlice::Elements {
                            first_element: half + block * rows,
                            len: rows,
                        },
                    });
                }
            }
            destinations
        }
    }
}

fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

fn format_shape(shape: &[usize]) -> String {
    format!("{shape:?}")
}

fn payload_error(file: WeightsFile, name: &str, message: &str) -> LoadError {
    LoadError::Payload {
        weights_file: file,
        message: format!("the tensor {name} {message}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framing::{DetectorConfig, FramingConfig, WeightsFile};
    use crate::network::VoiceActivityNetwork;

    fn census(framing: FramingConfig) -> Vec<ParameterCensusEntry> {
        let network = VoiceActivityNetwork::new(&burn::tensor::Device::flex(), framing);
        network.parameter_census()
    }

    #[test]
    fn every_parameter_of_the_release_layout_has_one_image() {
        let framing = FramingConfig::release();
        let inventory = SourceInventory {
            tensors: RELEASE_PARAMETERS
                .iter()
                .map(|spec| SourceTensor {
                    name: spec.name.to_owned(),
                    dtype: spec.dtype,
                    shape: spec.shape.to_vec(),
                })
                .collect(),
        };
        let proof = prove(
            &inventory,
            &census(framing),
            WeightsFile::ReleaseSafetensors,
            framing,
        )
        .expect("the release layout proves its keys");
        assert_eq!(proof.source_tensors, 15);
        assert_eq!(proof.graph_constants, 0);
        assert_eq!(proof.module_parameters, 27);
        assert_eq!(proof.destinations, 27);
        assert_eq!(
            RELEASE_PARAMETERS
                .iter()
                .map(|spec| spec.name)
                .collect::<Vec<_>>(),
            vec![
                "stft_conv.weight",
                "conv1.weight",
                "conv1.bias",
                "conv2.weight",
                "conv2.bias",
                "conv3.weight",
                "conv3.bias",
                "conv4.weight",
                "conv4.bias",
                "lstm_cell.weight_ih",
                "lstm_cell.weight_hh",
                "lstm_cell.bias_ih",
                "lstm_cell.bias_hh",
                "final_conv.weight",
                "final_conv.bias",
            ]
        );
        let destinations = RELEASE_PARAMETERS
            .iter()
            .flat_map(|spec| destinations_for(spec, framing))
            .map(|destination| destination.path)
            .collect::<Vec<_>>();
        assert_eq!(
            destinations,
            vec![
                "stft_conv.weight",
                "conv1.weight",
                "conv1.bias",
                "conv2.weight",
                "conv2.bias",
                "conv3.weight",
                "conv3.bias",
                "conv4.weight",
                "conv4.bias",
                "lstm.input_gate.input_transform.weight",
                "lstm.forget_gate.input_transform.weight",
                "lstm.cell_gate.input_transform.weight",
                "lstm.output_gate.input_transform.weight",
                "lstm.input_gate.hidden_transform.weight",
                "lstm.forget_gate.hidden_transform.weight",
                "lstm.cell_gate.hidden_transform.weight",
                "lstm.output_gate.hidden_transform.weight",
                "lstm.input_gate.input_transform.bias",
                "lstm.forget_gate.input_transform.bias",
                "lstm.cell_gate.input_transform.bias",
                "lstm.output_gate.input_transform.bias",
                "lstm.input_gate.hidden_transform.bias",
                "lstm.forget_gate.hidden_transform.bias",
                "lstm.cell_gate.hidden_transform.bias",
                "lstm.output_gate.hidden_transform.bias",
                "final_conv.weight",
                "final_conv.bias",
            ]
        );
    }

    #[test]
    fn every_parameter_of_the_baseline_layout_has_one_image() {
        let framing = FramingConfig::baseline();
        let mut tensors: Vec<SourceTensor> = BASELINE_PARAMETERS
            .iter()
            .map(|spec| SourceTensor {
                name: spec.name.to_owned(),
                dtype: spec.dtype,
                shape: spec.shape.to_vec(),
            })
            .collect();
        tensors.extend(BASELINE_CONSTANTS.iter().map(|spec| SourceTensor {
            name: spec.name.to_owned(),
            dtype: spec.dtype,
            shape: spec.shape.to_vec(),
        }));
        let inventory = SourceInventory { tensors };
        let proof = prove(
            &inventory,
            &census(framing),
            WeightsFile::BaselineOnnx,
            framing,
        )
        .expect("the baseline layout proves its keys");
        assert_eq!(proof.source_tensors, 14);
        assert_eq!(proof.graph_constants, 10);
        assert_eq!(proof.module_parameters, 27);
        assert_eq!(proof.destinations, 27);
        assert_eq!(
            BASELINE_PARAMETERS
                .iter()
                .map(|spec| spec.name)
                .collect::<Vec<_>>(),
            vec![
                "encoder.feature_extractor.forward_basis_buffer",
                "encoder.conv_layers.0.weight",
                "encoder.conv_layers.0.bias",
                "encoder.conv_layers.1.weight",
                "encoder.conv_layers.1.bias",
                "encoder.conv_layers.2.weight",
                "encoder.conv_layers.2.bias",
                "encoder.conv_layers.3.weight",
                "encoder.conv_layers.3.bias",
                "onnx::LSTM_209",
                "onnx::LSTM_210",
                "onnx::LSTM_211",
                "decoder.conv1d.weight",
                "decoder.conv1d.bias",
            ]
        );
        assert_eq!(
            BASELINE_CONSTANTS
                .iter()
                .map(|spec| spec.name)
                .collect::<Vec<_>>(),
            vec![
                "/encoder/feature_extractor/padding/Constant_4_output_0",
                "/encoder/feature_extractor/Constant_output_0",
                "/encoder/feature_extractor/Constant_17_output_0",
                "/encoder/feature_extractor/padding/Reshape_1_output_0",
                "_v_142",
                "_v_143",
                "_v_144",
                "_v_145",
                "_v_147",
                "_v_148",
            ]
        );
        let destinations = BASELINE_PARAMETERS
            .iter()
            .flat_map(|spec| destinations_for(spec, framing))
            .map(|destination| destination.path)
            .collect::<Vec<_>>();
        assert_eq!(
            destinations,
            vec![
                "stft_conv.weight",
                "conv1.weight",
                "conv1.bias",
                "conv2.weight",
                "conv2.bias",
                "conv3.weight",
                "conv3.bias",
                "conv4.weight",
                "conv4.bias",
                "lstm.input_gate.input_transform.weight",
                "lstm.output_gate.input_transform.weight",
                "lstm.forget_gate.input_transform.weight",
                "lstm.cell_gate.input_transform.weight",
                "lstm.input_gate.hidden_transform.weight",
                "lstm.output_gate.hidden_transform.weight",
                "lstm.forget_gate.hidden_transform.weight",
                "lstm.cell_gate.hidden_transform.weight",
                "lstm.input_gate.input_transform.bias",
                "lstm.output_gate.input_transform.bias",
                "lstm.forget_gate.input_transform.bias",
                "lstm.cell_gate.input_transform.bias",
                "lstm.input_gate.hidden_transform.bias",
                "lstm.output_gate.hidden_transform.bias",
                "lstm.forget_gate.hidden_transform.bias",
                "lstm.cell_gate.hidden_transform.bias",
                "final_conv.weight",
                "final_conv.bias",
            ]
        );
    }

    #[test]
    fn a_missing_parameter_tensor_is_refused() {
        let framing = FramingConfig::release();
        let mut tensors: Vec<SourceTensor> = RELEASE_PARAMETERS
            .iter()
            .map(|spec| SourceTensor {
                name: spec.name.to_owned(),
                dtype: spec.dtype,
                shape: spec.shape.to_vec(),
            })
            .collect();
        tensors.retain(|tensor| tensor.name != "lstm_cell.bias_hh");
        let inventory = SourceInventory { tensors };
        let error = prove(
            &inventory,
            &census(framing),
            WeightsFile::ReleaseSafetensors,
            framing,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            LoadError::MissingSourceTensor {
                name,
                ..
            } if name == "lstm_cell.bias_hh"
        ));
    }

    #[test]
    fn a_renamed_parameter_tensor_is_refused() {
        let framing = FramingConfig::baseline();
        let mut tensors: Vec<SourceTensor> = BASELINE_PARAMETERS
            .iter()
            .map(|spec| SourceTensor {
                name: spec.name.to_owned(),
                dtype: spec.dtype,
                shape: spec.shape.to_vec(),
            })
            .collect();
        tensors.extend(BASELINE_CONSTANTS.iter().map(|spec| SourceTensor {
            name: spec.name.to_owned(),
            dtype: spec.dtype,
            shape: spec.shape.to_vec(),
        }));
        let entry = tensors
            .iter_mut()
            .find(|tensor| tensor.name == "encoder.conv_layers.1.weight")
            .expect("the fixture holds the conv2 weight");
        entry.name = "encoder.conv_layers.1.weight_renamed".to_owned();
        let inventory = SourceInventory { tensors };
        let error = prove(
            &inventory,
            &census(framing),
            WeightsFile::BaselineOnnx,
            framing,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            LoadError::UnknownSourceTensor {
                name,
                ..
            } if name == "encoder.conv_layers.1.weight_renamed"
        ));
    }

    #[test]
    fn a_renamed_graph_constant_is_refused() {
        let framing = FramingConfig::baseline();
        let mut tensors: Vec<SourceTensor> = BASELINE_PARAMETERS
            .iter()
            .map(|spec| SourceTensor {
                name: spec.name.to_owned(),
                dtype: spec.dtype,
                shape: spec.shape.to_vec(),
            })
            .collect();
        tensors.extend(BASELINE_CONSTANTS.iter().map(|spec| SourceTensor {
            name: spec.name.to_owned(),
            dtype: spec.dtype,
            shape: spec.shape.to_vec(),
        }));
        let entry = tensors
            .iter_mut()
            .find(|tensor| tensor.name == "_v_142")
            .expect("the fixture holds the first slice constant");
        entry.name = "_v_142_renamed".to_owned();
        let inventory = SourceInventory { tensors };
        let error = prove(
            &inventory,
            &census(framing),
            WeightsFile::BaselineOnnx,
            framing,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            LoadError::UnknownSourceTensor {
                name,
                ..
            } if name == "_v_142_renamed"
        ));
    }

    #[test]
    fn a_wrong_shaped_source_tensor_is_refused() {
        let framing = FramingConfig::release();
        let mut tensors: Vec<SourceTensor> = RELEASE_PARAMETERS
            .iter()
            .map(|spec| SourceTensor {
                name: spec.name.to_owned(),
                dtype: spec.dtype,
                shape: spec.shape.to_vec(),
            })
            .collect();
        let entry = tensors
            .iter_mut()
            .find(|tensor| tensor.name == "conv1.weight")
            .expect("the fixture holds the first convolution weight");
        entry.shape = vec![128, 128, 3];
        let inventory = SourceInventory { tensors };
        let error = prove(
            &inventory,
            &census(framing),
            WeightsFile::ReleaseSafetensors,
            framing,
        )
        .unwrap_err();
        assert!(matches!(error, LoadError::SourceShape { name, .. } if name == "conv1.weight"));
    }

    #[test]
    fn the_config_chooses_the_layout() {
        assert_eq!(parameter_specs(WeightsFile::BaselineOnnx).len(), 14);
        assert_eq!(parameter_specs(WeightsFile::ReleaseSafetensors).len(), 15);
        let config = DetectorConfig::default();
        assert_eq!(config.weights_file(), WeightsFile::BaselineOnnx);
        let release = DetectorConfig::for_file(WeightsFile::ReleaseSafetensors);
        assert_eq!(release.weights_file(), WeightsFile::ReleaseSafetensors);
    }
}
