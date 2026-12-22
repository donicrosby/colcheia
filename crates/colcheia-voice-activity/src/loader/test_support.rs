//! Synthetic weights files for the host tests.
//!
//! The builders read the same layout tables the loader proves against, so a
//! fixture can never drift from the keys the loader expects, and every payload
//! is deterministic: element `index` of every tensor is `0.001 × (index + 1)`
//! (or `index − 2` for the graph's integer constants).

use super::mapping::{constant_specs, parameter_specs, SourceDType};
use crate::framing::WeightsFile;

/// A synthetic tensor and its payload.
#[derive(Clone, Debug)]
pub(crate) struct SyntheticTensor {
    /// The tensor's name.
    pub(crate) name: String,
    /// The tensor's dtype.
    pub(crate) dtype: SourceDType,
    /// The tensor's shape.
    pub(crate) shape: Vec<usize>,
    /// The tensor's raw little-endian payload.
    pub(crate) data: Vec<u8>,
}

/// The release safetensors file's fifteen tensors.
pub(crate) fn release_tensors() -> Vec<SyntheticTensor> {
    parameter_specs(WeightsFile::ReleaseSafetensors)
        .iter()
        .map(|spec| synthetic(spec.name, spec.dtype, spec.shape))
        .collect()
}

/// The baseline ONNX file's twenty-four initializers: its fourteen parameter
/// tensors and its ten graph constants.
pub(crate) fn baseline_initializers() -> Vec<SyntheticTensor> {
    let mut tensors: Vec<SyntheticTensor> = parameter_specs(WeightsFile::BaselineOnnx)
        .iter()
        .map(|spec| synthetic(spec.name, spec.dtype, spec.shape))
        .collect();
    tensors.extend(
        constant_specs(WeightsFile::BaselineOnnx)
            .iter()
            .map(|spec| synthetic(spec.name, spec.dtype, spec.shape)),
    );
    tensors
}

/// Build one synthetic tensor with a deterministic payload.
fn synthetic(name: &str, dtype: SourceDType, shape: &[usize]) -> SyntheticTensor {
    let elements = if shape.is_empty() {
        1
    } else {
        shape.iter().product()
    };
    let mut data = Vec::with_capacity(elements * dtype.bytes());
    for index in 0..elements {
        match dtype {
            SourceDType::F32 => {
                let value = 0.001 * (index as f32 + 1.0);
                data.extend_from_slice(&value.to_le_bytes());
            }
            SourceDType::I64 => {
                let value = index as i64 - 2;
                data.extend_from_slice(&value.to_le_bytes());
            }
            other => panic!("the synthetic builder does not support {}", other.name()),
        }
    }
    SyntheticTensor {
        name: name.to_owned(),
        dtype,
        shape: shape.to_vec(),
        data,
    }
}

/// Encode synthetic tensors as a safetensors file.
pub(crate) fn safetensors_bytes(tensors: &[SyntheticTensor]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for tensor in tensors {
        let start = data.len();
        data.extend_from_slice(&tensor.data);
        let end = data.len();
        header.insert(
            tensor.name.clone(),
            serde_json::json!({
                "dtype": tensor.dtype.name(),
                "shape": tensor.shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header = serde_json::Value::Object(header).to_string();
    let mut file = Vec::with_capacity(8 + header.len() + data.len());
    file.extend_from_slice(&(header.len() as u64).to_le_bytes());
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&data);
    file
}

/// Encode synthetic initializers as an ONNX model: `ModelProto.graph` holding
/// `GraphProto.initializer`.
pub(crate) fn onnx_bytes(initializers: &[SyntheticTensor]) -> Vec<u8> {
    let mut graph = Vec::new();
    for tensor in initializers {
        write_len_delimited(&mut graph, 5, &tensor_proto(tensor));
    }
    let mut model = Vec::new();
    write_len_delimited(&mut model, 7, &graph);
    model
}

fn tensor_proto(tensor: &SyntheticTensor) -> Vec<u8> {
    let mut proto = Vec::new();
    for dimension in &tensor.shape {
        write_varint_field(&mut proto, 1, *dimension as u64);
    }
    write_varint_field(&mut proto, 2, tensor.dtype.onnx_code());
    write_len_delimited(&mut proto, 8, tensor.name.as_bytes());
    write_len_delimited(&mut proto, 9, &tensor.data);
    proto
}

/// Encode synthetic initializers as an ONNX model whose named initializer
/// carries a packed `float_data` payload instead of `raw_data`.
pub(crate) fn onnx_bytes_with_packed_float_data(
    initializers: &[SyntheticTensor],
    name: &str,
    packed: &[u8],
) -> Vec<u8> {
    let mut graph = Vec::new();
    for tensor in initializers {
        let proto = if tensor.name == name {
            packed_float_proto(tensor, packed)
        } else {
            tensor_proto(tensor)
        };
        write_len_delimited(&mut graph, 5, &proto);
    }
    let mut model = Vec::new();
    write_len_delimited(&mut model, 7, &graph);
    model
}

fn packed_float_proto(tensor: &SyntheticTensor, packed: &[u8]) -> Vec<u8> {
    let mut proto = Vec::new();
    for dimension in &tensor.shape {
        write_varint_field(&mut proto, 1, *dimension as u64);
    }
    write_varint_field(&mut proto, 2, tensor.dtype.onnx_code());
    write_len_delimited(&mut proto, 8, tensor.name.as_bytes());
    write_len_delimited(&mut proto, 4, packed);
    proto
}

fn write_varint(output: &mut Vec<u8>, mut value: u64) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            output.push(byte);
            return;
        }
        output.push(byte | 0x80);
    }
}

fn write_varint_field(output: &mut Vec<u8>, field: u64, value: u64) {
    write_varint(output, field << 3);
    write_varint(output, value);
}

fn write_len_delimited(output: &mut Vec<u8>, field: u64, bytes: &[u8]) {
    write_varint(output, (field << 3) | 2);
    write_varint(output, bytes.len() as u64);
    output.extend_from_slice(bytes);
}
