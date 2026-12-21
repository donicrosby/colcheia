//! The header-only key proof and the two weights-file loaders.
//!
//! A loader reads the file's header first and proves the bidirectional key
//! equality against the module's parameter census. Only after that proof holds
//! does it read tensor payloads, cut each fused cell tensor into its gate
//! blocks, and apply the tensors to the network.

mod mapping;
mod onnx;
mod safetensors;
#[cfg(test)]
pub(crate) mod test_support;

use std::collections::BTreeMap;
use std::io::{Read, Seek};
use std::path::Path;

use burn::tensor::Device;
use burn_store::{ModuleSnapshot, PyTorchToBurnAdapter};

pub use crate::error::LoadError;
use crate::error::{LoadParseError, ParseFailure};
use crate::framing::{DetectorConfig, WeightsFile};
use crate::network::VoiceActivityNetwork;

/// The bidirectional key-equality proof a loader runs before any tensor loads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyProof {
    /// The file the proof ran on.
    pub weights_file: WeightsFile,
    /// The parameter source tensors the header declared. A fused cell tensor
    /// counts once here and lands on several module parameters below.
    pub source_tensors: usize,
    /// The graph constants the baseline graph declares beside its parameters;
    /// zero for the safetensors file.
    pub graph_constants: usize,
    /// The network's module parameters.
    pub module_parameters: usize,
    /// The parameter images the proof placed: one per module parameter, a
    /// fused tensor's gate blocks counting separately.
    pub destinations: usize,
}

/// A file's parsed header, in the format its layout uses.
enum Header {
    /// The release safetensors header.
    Safetensors(safetensors::Header),
    /// The baseline graph's initializer headers.
    Onnx(onnx::Header),
}

impl Header {
    fn inventory(&self) -> Result<mapping::SourceInventory, ParseFailure> {
        let tensors = match self {
            Self::Safetensors(header) => header
                .entries()
                .iter()
                .map(|(name, entry)| {
                    Ok(mapping::SourceTensor {
                        name: name.clone(),
                        dtype: mapping::SourceDType::from_safetensors(entry.dtype())?,
                        shape: entry.shape().to_vec(),
                    })
                })
                .collect::<Result<Vec<_>, ParseFailure>>()?,
            Self::Onnx(header) => header
                .initializers
                .iter()
                .map(|initializer| {
                    Ok(mapping::SourceTensor {
                        name: initializer.name.clone(),
                        dtype: mapping::SourceDType::from_onnx(initializer.data_type)?,
                        shape: initializer.dims.clone(),
                    })
                })
                .collect::<Result<Vec<_>, ParseFailure>>()?,
        };
        Ok(mapping::SourceInventory { tensors })
    }

    fn read_payloads<R: Read + Seek>(
        &self,
        reader: &mut R,
        names: &std::collections::BTreeSet<String>,
    ) -> Result<BTreeMap<String, Vec<u8>>, LoadParseError> {
        match self {
            Self::Safetensors(header) => {
                let mut payloads = BTreeMap::new();
                for name in names {
                    payloads.insert(
                        name.clone(),
                        safetensors::read_payload(reader, header, name)
                            .map_err(LoadParseError::from)?,
                    );
                }
                Ok(payloads)
            }
            Self::Onnx(_) => onnx::read_payloads(reader, names),
        }
    }
}

/// Load a network from a weights file.
///
/// The file's header is read first and its keys proved against the network's
/// parameters; only then are payloads read and applied.
///
/// # Errors
///
/// Returns [`LoadError::Io`] when the file cannot be read;
/// [`LoadError::Header`] with its `failure` when the header is malformed; a
/// key-proof variant ([`LoadError::MissingSourceTensor`],
/// [`LoadError::UnknownSourceTensor`], [`LoadError::DuplicateSourceTensor`],
/// [`LoadError::SourceDType`], [`LoadError::SourceShape`],
/// [`LoadError::DuplicateParameter`], [`LoadError::UnfilledSourceTensor`],
/// [`LoadError::MissingParameter`], [`LoadError::ParameterShape`],
/// [`LoadError::ParameterDType`]) when the header does not prove the key
/// equality; [`LoadError::Payload`], [`LoadError::MalformedPayload`] with its
/// `failure`, or [`LoadError::PackedFloatWidth`] with its `bytes` when a
/// payload cannot be read or parsed; and [`LoadError::Apply`] when the
/// framework refuses the tensor application.
pub fn load_network(
    path: impl AsRef<Path>,
    device: &Device,
    config: &DetectorConfig,
) -> Result<(VoiceActivityNetwork, KeyProof), LoadError> {
    let path = path.as_ref();
    let file = std::fs::File::open(path).map_err(|source| LoadError::Io { source })?;
    let mut reader = std::io::BufReader::new(file);
    load_network_from_reader(&mut reader, device, config)
}

/// Load a network from a weights file held in memory.
///
/// # Errors
///
/// As [`load_network`].
pub fn load_network_from_bytes(
    bytes: &[u8],
    device: &Device,
    config: &DetectorConfig,
) -> Result<(VoiceActivityNetwork, KeyProof), LoadError> {
    let mut reader = std::io::Cursor::new(bytes);
    load_network_from_reader(&mut reader, device, config)
}

fn load_network_from_reader<R: Read + Seek>(
    reader: &mut R,
    device: &Device,
    config: &DetectorConfig,
) -> Result<(VoiceActivityNetwork, KeyProof), LoadError> {
    let file = config.weights_file();
    let header = match file {
        WeightsFile::ReleaseSafetensors => {
            Header::Safetensors(safetensors::read_header(reader).map_err(|failure| {
                LoadError::Header {
                    weights_file: file,
                    failure,
                }
            })?)
        }
        WeightsFile::BaselineOnnx => {
            Header::Onnx(onnx::read_header(reader).map_err(|error| header_load_error(file, error))?)
        }
    };

    let inventory = header.inventory().map_err(|failure| LoadError::Header {
        weights_file: file,
        failure,
    })?;

    let mut network = VoiceActivityNetwork::new(device, config.framing());
    let census = network.parameter_census();
    let proof = mapping::prove(&inventory, &census, file, config.framing())?;

    let names: std::collections::BTreeSet<String> = mapping::parameter_specs(file)
        .iter()
        .map(|spec| spec.name.to_owned())
        .collect();
    let payloads = header
        .read_payloads(reader, &names)
        .map_err(|error| payload_load_error(file, error))?;
    let tensors = mapping::parameter_tensors(&payloads, file, config.framing())?;

    let result = network.apply(tensors, None, Some(Box::new(PyTorchToBurnAdapter)), true);
    if !result.errors.is_empty()
        || !result.missing.is_empty()
        || !result.unused.is_empty()
        || result.applied.len() != census.len()
    {
        return Err(LoadError::Apply {
            message: format!(
                "applied {} of {} parameters; missing {:?}; unused {:?}; errors {:?}",
                result.applied.len(),
                census.len(),
                result.missing,
                result.unused,
                result.errors
            ),
        });
    }

    Ok((network, proof))
}

/// Attach the logical file to a header parse error.
fn header_load_error(weights_file: WeightsFile, error: LoadParseError) -> LoadError {
    match error {
        LoadParseError::Malformed(failure) => LoadError::Header {
            weights_file,
            failure,
        },
        LoadParseError::PackedFloatWidth { bytes } => LoadError::PackedFloatWidth {
            weights_file,
            bytes,
        },
    }
}

/// Attach the logical file to a payload parse error.
fn payload_load_error(weights_file: WeightsFile, error: LoadParseError) -> LoadError {
    match error {
        LoadParseError::Malformed(failure) => LoadError::MalformedPayload {
            weights_file,
            failure,
        },
        LoadParseError::PackedFloatWidth { bytes } => LoadError::PackedFloatWidth {
            weights_file,
            bytes,
        },
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use burn::module::{Module, ModuleVisitor, Param};
    use burn::tensor::{Device, Tensor};

    use super::test_support;
    use super::*;
    use crate::framing::FramingConfig;

    fn release_config() -> DetectorConfig {
        DetectorConfig::for_file(WeightsFile::ReleaseSafetensors)
    }

    fn baseline_config() -> DetectorConfig {
        DetectorConfig::default()
    }

    fn release_bytes() -> Vec<u8> {
        test_support::safetensors_bytes(&test_support::release_tensors())
    }

    fn baseline_bytes() -> Vec<u8> {
        test_support::onnx_bytes(&test_support::baseline_initializers())
    }

    #[test]
    fn the_release_file_loads_and_proves_its_keys() {
        let device = Device::flex();
        let (network, proof) =
            load_network_from_bytes(&release_bytes(), &device, &release_config())
                .expect("the synthetic release file loads");
        assert_eq!(proof.weights_file, WeightsFile::ReleaseSafetensors);
        assert_eq!(proof.source_tensors, 15);
        assert_eq!(proof.graph_constants, 0);
        assert_eq!(proof.module_parameters, 27);
        assert_eq!(proof.destinations, 27);
        assert_eq!(network.framing(), FramingConfig::release());

        let (probabilities, state) = network
            .forward(Tensor::<2>::zeros([1, 576], &device), None)
            .expect("the recurrent step succeeds");
        assert_eq!(probabilities.dims().to_vec(), vec![1, 1]);
        assert_eq!(state.hidden.dims().to_vec(), vec![1, 128]);
        let value = probabilities
            .reshape([1])
            .into_data()
            .try_to_vec::<f32>()
            .expect("a float probability")[0];
        assert!(value.is_finite(), "the loaded forward is finite: {value}");
        assert!(
            (0.0..=1.0).contains(&value),
            "the sigmoid output is a probability"
        );
    }

    #[test]
    fn the_baseline_file_loads_and_proves_its_keys() {
        let device = Device::flex();
        let (network, proof) =
            load_network_from_bytes(&baseline_bytes(), &device, &baseline_config())
                .expect("the synthetic baseline file loads");
        assert_eq!(proof.weights_file, WeightsFile::BaselineOnnx);
        assert_eq!(proof.source_tensors, 14);
        assert_eq!(proof.graph_constants, 10);
        assert_eq!(proof.module_parameters, 27);
        assert_eq!(proof.destinations, 27);
        assert_eq!(network.framing(), FramingConfig::baseline());

        let (probabilities, _state) = network
            .forward(Tensor::<2>::zeros([1, 576], &device), None)
            .expect("the recurrent step succeeds");
        assert_eq!(probabilities.dims().to_vec(), vec![1, 1]);
    }

    #[test]
    fn a_missing_release_key_is_refused() {
        let mut tensors = test_support::release_tensors();
        tensors.retain(|tensor| tensor.name != "conv1.bias");
        let bytes = test_support::safetensors_bytes(&tensors);
        let error = load_network_from_bytes(&bytes, &Device::flex(), &release_config())
            .expect_err("a missing key is refused");
        assert!(matches!(
            error,
            LoadError::MissingSourceTensor { name, .. } if name == "conv1.bias"
        ));
    }

    #[test]
    fn a_renamed_release_key_is_refused() {
        let mut tensors = test_support::release_tensors();
        let entry = tensors
            .iter_mut()
            .find(|tensor| tensor.name == "conv1.bias")
            .expect("the fixture holds the first convolution bias");
        entry.name = "conv1.bias_renamed".to_owned();
        let bytes = test_support::safetensors_bytes(&tensors);
        let error = load_network_from_bytes(&bytes, &Device::flex(), &release_config())
            .expect_err("a renamed key is refused");
        assert!(matches!(
            error,
            LoadError::UnknownSourceTensor { name, .. } if name == "conv1.bias_renamed"
        ));
    }

    #[test]
    fn a_missing_baseline_parameter_is_refused() {
        let mut initializers = test_support::baseline_initializers();
        initializers.retain(|tensor| tensor.name != "encoder.conv_layers.0.weight");
        let bytes = test_support::onnx_bytes(&initializers);
        let error = load_network_from_bytes(&bytes, &Device::flex(), &baseline_config())
            .expect_err("a missing parameter initializer is refused");
        assert!(matches!(
            error,
            LoadError::MissingSourceTensor { name, .. } if name == "encoder.conv_layers.0.weight"
        ));
    }

    #[test]
    fn a_renamed_baseline_parameter_is_refused() {
        let mut initializers = test_support::baseline_initializers();
        let entry = initializers
            .iter_mut()
            .find(|tensor| tensor.name == "decoder.conv1d.bias")
            .expect("the fixture holds the projection bias");
        entry.name = "decoder.conv1d.bias_renamed".to_owned();
        let bytes = test_support::onnx_bytes(&initializers);
        let error = load_network_from_bytes(&bytes, &Device::flex(), &baseline_config())
            .expect_err("a renamed parameter initializer is refused");
        assert!(matches!(
            error,
            LoadError::UnknownSourceTensor { name, .. } if name == "decoder.conv1d.bias_renamed"
        ));
    }

    #[test]
    fn a_missing_graph_constant_is_refused() {
        let mut initializers = test_support::baseline_initializers();
        initializers.retain(|tensor| tensor.name != "_v_142");
        let bytes = test_support::onnx_bytes(&initializers);
        let error = load_network_from_bytes(&bytes, &Device::flex(), &baseline_config())
            .expect_err("a missing graph constant is refused");
        assert!(matches!(
            error,
            LoadError::MissingSourceTensor { name, .. } if name == "_v_142"
        ));
    }

    #[test]
    fn a_renamed_graph_constant_is_refused() {
        let mut initializers = test_support::baseline_initializers();
        let entry = initializers
            .iter_mut()
            .find(|tensor| tensor.name == "_v_142")
            .expect("the fixture holds the first slice constant");
        entry.name = "_v_142_renamed".to_owned();
        let bytes = test_support::onnx_bytes(&initializers);
        let error = load_network_from_bytes(&bytes, &Device::flex(), &baseline_config())
            .expect_err("a renamed graph constant is refused");
        assert!(matches!(
            error,
            LoadError::UnknownSourceTensor { name, .. } if name == "_v_142_renamed"
        ));
    }

    #[test]
    fn the_key_proof_runs_before_any_payload_is_read() {
        // The header proves the keys, then the payload read fails: the error is
        // a payload error, not a key error.
        let mut bytes = release_bytes();
        bytes.truncate(bytes.len() - 7);
        let error = load_network_from_bytes(&bytes, &Device::flex(), &release_config())
            .expect_err("a truncated payload is refused after the key proof");
        assert!(
            matches!(error, LoadError::MalformedPayload { .. }),
            "expected a payload error, got {error:?}"
        );

        let mut initializers = test_support::baseline_initializers();
        initializers
            .iter_mut()
            .find(|tensor| tensor.name == "encoder.conv_layers.0.weight")
            .expect("the fixture holds the first convolution weight")
            .data
            .clear();
        let bytes = test_support::onnx_bytes(&initializers);
        let error = load_network_from_bytes(&bytes, &Device::flex(), &baseline_config())
            .expect_err("an empty payload is refused after the key proof");
        assert!(
            matches!(error, LoadError::Payload { .. }),
            "expected a payload error, got {error:?}"
        );
    }

    #[test]
    fn a_renamed_key_wins_over_a_truncated_payload() {
        let mut tensors = test_support::release_tensors();
        let entry = tensors
            .iter_mut()
            .find(|tensor| tensor.name == "conv1.bias")
            .expect("the fixture holds the first convolution bias");
        entry.name = "conv1.bias_renamed".to_owned();
        let mut bytes = test_support::safetensors_bytes(&tensors);
        bytes.truncate(bytes.len() - 7);
        let error = load_network_from_bytes(&bytes, &Device::flex(), &release_config())
            .expect_err("the key proof refuses before the payload is read");
        assert!(matches!(
            error,
            LoadError::UnknownSourceTensor { name, .. } if name == "conv1.bias_renamed"
        ));
    }

    #[test]
    fn the_file_choice_selects_the_parser() {
        let error = load_network_from_bytes(&baseline_bytes(), &Device::flex(), &release_config())
            .expect_err("the ONNX file is not a safetensors file");
        assert!(matches!(error, LoadError::Header { .. }), "got {error:?}");
        let error = load_network_from_bytes(&release_bytes(), &Device::flex(), &baseline_config())
            .expect_err("the safetensors file is not an ONNX model");
        assert!(matches!(error, LoadError::Header { .. }), "got {error:?}");
    }

    /// A temporary directory that removes itself when the test ends.
    struct TemporaryDirectory {
        path: std::path::PathBuf,
    }

    impl TemporaryDirectory {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "colcheia-voice-activity-{name}-{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("the temporary directory is created");
            Self { path }
        }

        fn write(&self, name: &str, bytes: &[u8]) -> std::path::PathBuf {
            let path = self.path.join(name);
            std::fs::write(&path, bytes).expect("the weights fixture is written");
            path
        }
    }

    impl Drop for TemporaryDirectory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn assert_path_free_refusal(error: &LoadError, temporary: &std::path::Path, violation: &str) {
        let message = error.to_string();
        let temporary = temporary.display().to_string();
        assert!(
            !message.contains(&temporary),
            "the message names the temporary directory: {message}"
        );
        assert!(
            message.contains(violation),
            "the message does not name the {violation:?} violation: {message}"
        );
    }

    fn safetensors_with_json_header(header: &str) -> Vec<u8> {
        let mut file = Vec::new();
        file.extend_from_slice(&(header.len() as u64).to_le_bytes());
        file.extend_from_slice(header.as_bytes());
        file
    }

    #[test]
    fn malformed_weights_are_typed_load_errors() {
        let temporary = TemporaryDirectory::new("malformed-weights");
        let device = Device::flex();

        let missing = temporary.path.join("absent.safetensors");
        let error = load_network(&missing, &device, &release_config())
            .expect_err("an absent weights file is refused");
        assert!(matches!(error, LoadError::Io { .. }), "got {error:?}");
        assert_path_free_refusal(&error, &temporary.path, "could not be read");

        let header = temporary.write(
            "bad-header.safetensors",
            &safetensors_with_json_header("not a tensor header"),
        );
        let error = load_network(&header, &device, &release_config())
            .expect_err("a non-JSON safetensors header is refused");
        assert!(
            matches!(
                error,
                LoadError::Header {
                    weights_file: WeightsFile::ReleaseSafetensors,
                    failure: ParseFailure::Header,
                }
            ),
            "got {error:?}"
        );
        assert_path_free_refusal(&error, &temporary.path, "header");

        let tensor_info = temporary.write(
            "bad-tensor-info.safetensors",
            &safetensors_with_json_header(
                r#"{"conv1.bias":{"dtype":"F32","shape":7,"data_offsets":[0,4]}}"#,
            ),
        );
        let error = load_network(&tensor_info, &device, &release_config())
            .expect_err("a safetensors entry of the wrong form is refused");
        assert!(
            matches!(
                error,
                LoadError::Header {
                    failure: ParseFailure::TensorInfo,
                    ..
                }
            ),
            "got {error:?}"
        );
        assert_path_free_refusal(&error, &temporary.path, "tensor info");

        let offset = temporary.write(
            "bad-offset.safetensors",
            &safetensors_with_json_header(
                r#"{"conv1.bias":{"dtype":"F32","shape":[128],"data_offsets":[4,0]}}"#,
            ),
        );
        let error = load_network(&offset, &device, &release_config())
            .expect_err("a safetensors entry whose range runs backwards is refused");
        assert!(
            matches!(
                error,
                LoadError::Header {
                    failure: ParseFailure::Offset,
                    ..
                }
            ),
            "got {error:?}"
        );
        assert_path_free_refusal(&error, &temporary.path, "offset");

        let mut truncated = release_bytes();
        truncated.truncate(truncated.len() - 7);
        let payload = temporary.write("truncated-payload.safetensors", &truncated);
        let error = load_network(&payload, &device, &release_config())
            .expect_err("a truncated payload is refused after the key proof");
        assert!(
            matches!(
                error,
                LoadError::MalformedPayload {
                    weights_file: WeightsFile::ReleaseSafetensors,
                    failure: ParseFailure::Io(std::io::ErrorKind::UnexpectedEof),
                }
            ),
            "got {error:?}"
        );
        assert_path_free_refusal(&error, &temporary.path, "payload could not be read");

        let mut tensors = test_support::release_tensors();
        tensors.retain(|tensor| tensor.name != "conv1.bias");
        let bytes = test_support::safetensors_bytes(&tensors);
        let partial = temporary.write("partial-keys.safetensors", &bytes);
        let error = load_network(&partial, &device, &release_config())
            .expect_err("a missing source key is refused");
        assert!(
            matches!(
                error,
                LoadError::MissingSourceTensor { ref name, .. } if name == "conv1.bias"
            ),
            "got {error:?}"
        );
        assert_path_free_refusal(&error, &temporary.path, "holds no tensor named");

        let mut tensors = test_support::release_tensors();
        tensors
            .iter_mut()
            .find(|tensor| tensor.name == "conv1.bias")
            .expect("the fixture holds the first convolution bias")
            .name = "conv1.bias_renamed".to_owned();
        let bytes = test_support::safetensors_bytes(&tensors);
        let renamed = temporary.write("renamed-keys.safetensors", &bytes);
        let error = load_network(&renamed, &device, &release_config())
            .expect_err("a renamed source key is refused");
        assert!(
            matches!(
                error,
                LoadError::UnknownSourceTensor { ref name, .. } if name == "conv1.bias_renamed"
            ),
            "got {error:?}"
        );
        assert_path_free_refusal(&error, &temporary.path, "does not know");

        let mut tensors = test_support::release_tensors();
        tensors
            .iter_mut()
            .find(|tensor| tensor.name == "conv1.bias")
            .expect("the fixture holds the first convolution bias")
            .shape = vec![127];
        let bytes = test_support::safetensors_bytes(&tensors);
        let dimension = temporary.write("bad-dimension.safetensors", &bytes);
        let error = load_network(&dimension, &device, &release_config())
            .expect_err("a dimension that does not fit the layout is refused");
        assert!(
            matches!(error, LoadError::SourceShape { ref name, .. } if name == "conv1.bias"),
            "got {error:?}"
        );
        assert_path_free_refusal(&error, &temporary.path, "has shape");

        let initializers = test_support::baseline_initializers();
        let packed = test_support::onnx_bytes_with_packed_float_data(
            &initializers,
            "encoder.conv_layers.0.weight",
            &[0x01, 0x02, 0x03],
        );
        let packed = temporary.write("packed-width.onnx", &packed);
        let error = load_network(&packed, &device, &baseline_config())
            .expect_err("a packed ONNX payload of three bytes is refused");
        assert!(
            matches!(
                error,
                LoadError::PackedFloatWidth {
                    weights_file: WeightsFile::BaselineOnnx,
                    bytes: 3,
                }
            ),
            "got {error:?}"
        );
        assert_path_free_refusal(&error, &temporary.path, "multiple of four");
    }

    #[test]
    fn packed_float_width_is_a_typed_error() {
        let initializers = test_support::baseline_initializers();
        let bytes = test_support::onnx_bytes_with_packed_float_data(
            &initializers,
            "encoder.conv_layers.0.weight",
            &[0x01, 0x02, 0x03],
        );
        let error = load_network_from_bytes(&bytes, &Device::flex(), &baseline_config())
            .expect_err("a packed float payload whose width is not a multiple of four is refused");
        assert!(
            matches!(
                error,
                LoadError::PackedFloatWidth {
                    weights_file: WeightsFile::BaselineOnnx,
                    bytes: 3,
                }
            ),
            "got {error:?}"
        );
        assert!(
            error.to_string().contains("not a multiple of four"),
            "the message does not name the packed-width violation: {error}"
        );
    }

    #[derive(Default)]
    struct ParameterValues {
        path: Vec<String>,
        values: BTreeMap<String, Vec<f32>>,
    }

    impl ModuleVisitor for ParameterValues {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            let values = param
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .expect("an F32 parameter");
            self.values.insert(self.path.join("."), values);
        }

        fn enter_module(&mut self, name: &str, container_type: &str) {
            if !container_type.starts_with("Enum:") {
                self.path.push(name.to_owned());
            }
        }

        fn exit_module(&mut self, _name: &str, container_type: &str) {
            if !container_type.starts_with("Enum:") {
                self.path.pop();
            }
        }
    }

    fn parameter_values(network: &VoiceActivityNetwork) -> BTreeMap<String, Vec<f32>> {
        let mut visitor = ParameterValues::default();
        network.visit(&mut visitor);
        visitor.values
    }

    fn element(data: &[u8], index: usize) -> f32 {
        let bytes: [u8; 4] = data[index * 4..index * 4 + 4]
            .try_into()
            .expect("an F32 element");
        f32::from_le_bytes(bytes)
    }

    #[test]
    fn the_fused_cell_blocks_land_on_the_release_gate_order() {
        let device = Device::flex();
        let tensors = test_support::release_tensors();
        let tensor = |name: &str| {
            tensors
                .iter()
                .find(|tensor| tensor.name == name)
                .unwrap_or_else(|| panic!("the fixture holds {name}"))
        };
        let (network, _proof) =
            load_network_from_bytes(&release_bytes(), &device, &release_config())
                .expect("the synthetic release file loads");
        let values = parameter_values(&network);

        let weight_ih = &tensor("lstm_cell.weight_ih").data;
        let input_gate = &values["lstm.input_gate.input_transform.weight"];
        let output_gate = &values["lstm.output_gate.input_transform.weight"];
        for row in 0..128 {
            for column in 0..128 {
                assert_eq!(
                    input_gate[row * 128 + column].to_bits(),
                    element(weight_ih, column * 128 + row).to_bits(),
                    "the input gate is the transposed first block"
                );
                assert_eq!(
                    output_gate[row * 128 + column].to_bits(),
                    element(weight_ih, (3 * 128 + column) * 128 + row).to_bits(),
                    "the output gate is the transposed fourth block"
                );
            }
        }

        let bias_ih = &tensor("lstm_cell.bias_ih").data;
        let candidate_bias = &values["lstm.cell_gate.input_transform.bias"];
        for (index, value) in candidate_bias.iter().enumerate() {
            assert_eq!(
                value.to_bits(),
                element(bias_ih, 2 * 128 + index).to_bits(),
                "the candidate gate is the third bias block"
            );
        }
    }

    #[test]
    fn the_fused_cell_blocks_land_on_the_baseline_gate_order_and_split_the_bias() {
        let device = Device::flex();
        let initializers = test_support::baseline_initializers();
        let initializer = |name: &str| {
            initializers
                .iter()
                .find(|tensor| tensor.name == name)
                .unwrap_or_else(|| panic!("the fixture holds {name}"))
        };
        let (network, _proof) =
            load_network_from_bytes(&baseline_bytes(), &device, &baseline_config())
                .expect("the synthetic baseline file loads");
        let values = parameter_values(&network);

        let weights = &initializer("onnx::LSTM_209").data;
        let output_gate = &values["lstm.output_gate.input_transform.weight"];
        for row in 0..128 {
            for column in 0..128 {
                assert_eq!(
                    output_gate[row * 128 + column].to_bits(),
                    element(weights, (128 + column) * 128 + row).to_bits(),
                    "the second row block is the output gate in the baseline order"
                );
            }
        }

        let biases = &initializer("onnx::LSTM_211").data;
        let output_bias = &values["lstm.output_gate.input_transform.bias"];
        let forget_hidden_bias = &values["lstm.forget_gate.hidden_transform.bias"];
        for index in 0..128 {
            assert_eq!(
                output_bias[index].to_bits(),
                element(biases, 128 + index).to_bits(),
                "the first bias half's second block is the output gate's input bias"
            );
            assert_eq!(
                forget_hidden_bias[index].to_bits(),
                element(biases, 512 + 2 * 128 + index).to_bits(),
                "the second bias half's third block is the forget gate's recurrent bias"
            );
        }
    }
}
