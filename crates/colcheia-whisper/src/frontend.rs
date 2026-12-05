//! The Whisper log-mel frontend: audio in, log-mel out (spec §4.1).
//!
//! The pipeline is f32 throughout — the sole exception to the engine's F16
//! policy (spec §3) — and the result is cast to F16 at the output boundary.
//! It mirrors the reference pipeline the pin-bump spike's harness ran as its
//! Whisper STFT cell at the bumped pins (spec §4.1): measured 2026-12-01, the
//! cell passed parity against the torch reference (RFE 3.830e-07).

use std::fmt;

use burn::module::Module;
use burn::signal::{stft, StftOptions};
use burn::tensor::{DType, Device, Tensor, TensorData};

use crate::config::{WhisperModelConfig, WhisperPreprocessorConfig};

/// The 400-sample Hann window, committed for reproducibility by
/// `scripts/make_frontend_constants.py`.
const HANN_WINDOW_NPY: &[u8] = include_bytes!("../frontend/hann_window_400.npy");

/// The `(128, 201)` slaney mel filterbank, committed for reproducibility by
/// `scripts/make_frontend_constants.py`. Whisper checkpoints do not ship the
/// filterbank; the Hugging Face `WhisperFeatureExtractor` computes it from the
/// sampling rate (spec §4.1, §6.2, §11.11).
const MEL_FILTERBANK_NPY: &[u8] = include_bytes!("../frontend/mel_filterbank_128x201.npy");

const N_FFT: usize = 400;
const HOP_LENGTH: usize = 160;
const WIN_LENGTH: usize = 400;
const N_FFT_BINS: usize = N_FFT / 2 + 1;

/// The clamp floor before the natural log. Safe in f32 (its smallest subnormal
/// is ~1e-45) (spec §4.1 step 5).
const LOG_FLOOR: f32 = 1e-10;

/// The dynamic-range floor: the log-mel is clipped to `max - 8` decibels
/// (spec §4.1 step 5).
const MAX_LOG_DECIBELS: f32 = 8.0;

/// Reasons the frontend cannot be built from a configuration record.
///
/// The embedded Hann window and mel filterbank are fixed-shape arrays; a record
/// whose mel-bin count or STFT size disagrees with them is refused rather than
/// mis-fed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrontendError {
    /// The configured mel-bin count does not match the embedded filterbank.
    MelBins {
        /// The `num_mel_bins` the configuration carries.
        configured: u32,
        /// The embedded filterbank's shape.
        filterbank: [usize; 2],
    },
    /// The configured `n_fft` does not match the embedded window length.
    Nfft {
        /// The `n_fft` the preprocessor configuration carries.
        configured: u32,
        /// The embedded Hann window's length.
        window: usize,
    },
}

impl fmt::Display for FrontendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MelBins {
                configured,
                filterbank,
            } => write!(
                f,
                "num_mel_bins: the embedded filterbank is {} × {}, but the configuration names {configured} mel bins",
                filterbank[0], filterbank[1]
            ),
            Self::Nfft { configured, window } => write!(
                f,
                "n_fft: the embedded window is {window} samples, but the configuration names n_fft {configured}"
            ),
        }
    }
}

impl std::error::Error for FrontendError {}

/// The Whisper log-mel frontend.
#[derive(Module, Debug)]
pub struct WhisperFrontend {
    /// `(num_mel_bins, 201)`, f32, embedded from the committed `.npy`.
    pub mel_filters: Tensor<2>,
}

impl WhisperFrontend {
    /// Build the frontend from the configuration record, embedding the
    /// committed filterbank.
    ///
    /// # Errors
    ///
    /// Returns [`FrontendError::MelBins`] when the record's `num_mel_bins` does
    /// not match the embedded filterbank's first dimension, and
    /// [`FrontendError::Nfft`] when the preprocessor record's `n_fft` does not
    /// match the embedded window length.
    pub fn new(
        device: &Device,
        model: &WhisperModelConfig,
        preprocessor: &WhisperPreprocessorConfig,
    ) -> Result<Self, FrontendError> {
        if preprocessor.n_fft as usize != N_FFT {
            return Err(FrontendError::Nfft {
                configured: preprocessor.n_fft,
                window: WIN_LENGTH,
            });
        }
        let (values, shape) = parse_npy_f32(MEL_FILTERBANK_NPY);
        let filterbank = [shape[0], shape[1]];
        if model.num_mel_bins as usize != filterbank[0] {
            return Err(FrontendError::MelBins {
                configured: model.num_mel_bins,
                filterbank,
            });
        }
        assert_eq!(shape, vec![filterbank[0], N_FFT_BINS], "filterbank shape");
        let mel_filters = Tensor::from_data(TensorData::new(values, filterbank), device);
        Ok(Self { mel_filters })
    }

    /// Raw audio `(batch, samples)` at 16 kHz -> log-mel `(batch, 128, 3000)`
    /// in F16 (spec §4.1).
    pub fn forward(&self, audio: Tensor<2>) -> Tensor<3> {
        self.log_mel_f32(audio).cast(DType::F16)
    }

    /// Raw audio -> log-mel in f32, before the F16 output cast.
    ///
    /// This is the precision class the frontend conformance sub-test compares
    /// against the torch fp64 reference (spec §6.2); [`Self::forward`] is this
    /// pipeline followed by the boundary cast to F16 (spec §3).
    pub fn log_mel_f32(&self, audio: Tensor<2>) -> Tensor<3> {
        let device = audio.device();

        // The frontend computes in f32 (spec §3).
        let audio = audio.cast(DType::F32);

        let (window_values, window_shape) = parse_npy_f32(HANN_WINDOW_NPY);
        assert_eq!(window_shape, vec![WIN_LENGTH], "hann window shape");
        let window = Tensor::from_data(TensorData::new(window_values, [WIN_LENGTH]), &device);

        // 1. STFT. center/reflect matches the reference (VERIFIED —
        //    `crates/burn-signal/src/functions/stft.rs:18` at the pin); a
        //    non-power-of-two n_fft routes through `bluestein_dft`
        //    (`crates/burn-signal/src/functions/fft.rs`).
        let spectrum = stft(
            audio,
            Some(window),
            StftOptions {
                n_fft: N_FFT,
                hop_length: HOP_LENGTH,
                win_length: Some(WIN_LENGTH),
                center: true,
                onesided: true,
            },
        );

        // 2. Power |X|^2 from the real/imaginary pair, then 3. drop the last
        //    frame (the reference's `stft[..., :-1]`): 3001 frames -> 3000 for a
        //    30 s, 16 kHz window (spec §4.1 steps 2-3).
        let frames = spectrum.dims()[1] - 1;
        let re: Tensor<3> = spectrum.clone().narrow(3, 0, 1).squeeze_dim(3);
        let im: Tensor<3> = spectrum.narrow(3, 1, 1).squeeze_dim(3);
        let power = re.clone() * re + im.clone() * im;
        let power = power.narrow(1, 0, frames);

        // 4. Mel projection: (batch, n_freqs, frames) x (128, 201).
        let power = power.swap_dims(1, 2);
        let mel = self.mel_filters.clone().unsqueeze::<3>().matmul(power);

        // 5. Natural log with the 1e-10 floor and the max-8 dB clip. The max is
        //    taken on the natural-log values before the LN_10 division, as in
        //    the reference (spec §4.1 step 5).
        let log = mel.clamp_min(LOG_FLOOR).log();
        let max: f32 = log.clone().max().into_scalar();
        let log = log
            .mul_scalar(1.0 / std::f32::consts::LN_10)
            .clamp_min(max / std::f32::consts::LN_10 - MAX_LOG_DECIBELS);

        // 6. Normalize into [0, 1] (spec §4.1 step 6). The F16 boundary cast is
        //    applied by `forward`, not here (§3).
        (log + 4.0) / 4.0
    }
}

/// Minimal dependency-free reader for a C-order `.npy` of little-endian f32.
///
/// Only the fields the committed constants use are supported: `descr` of
/// `'<f4'`, `fortran_order` false, and an integer shape tuple.
fn parse_npy_f32(bytes: &[u8]) -> (Vec<f32>, Vec<usize>) {
    assert!(bytes.len() > 10, "npy file too short");
    assert_eq!(&bytes[..6], b"\x93NUMPY", "npy magic");
    let major = bytes[6];
    let (header_offset, header_len) = if major == 1 {
        (10usize, u16::from_le_bytes([bytes[8], bytes[9]]) as usize)
    } else {
        (
            12,
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
        )
    };
    let header = std::str::from_utf8(&bytes[header_offset..header_offset + header_len])
        .expect("npy header is utf-8");
    assert!(header.contains("'descr': '<f4'"), "npy descr: {header}");
    assert!(
        header.contains("'fortran_order': False"),
        "npy fortran_order: {header}"
    );

    let shape = parse_shape(header);
    let data = &bytes[header_offset + header_len..];
    let count: usize = shape.iter().product();
    assert_eq!(data.len(), count * 4, "npy payload length");
    let (words, _rest) = data.as_chunks::<4>();
    let values = words
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect();
    (values, shape)
}

/// Parse the `'shape': (a, b, ...)` tuple out of an npy header string.
fn parse_shape(header: &str) -> Vec<usize> {
    let start = header.find("'shape': (").expect("npy shape field") + "'shape': (".len();
    let rest = &header[start..];
    let end = rest.find(')').expect("npy shape close");
    rest[..end]
        .split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(|item| item.parse::<usize>().expect("npy shape entry"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::WhisperModelConfig;

    /// The committed checkpoint's `config.json`, verbatim.
    const COMMITTED_CONFIG_JSON: &str =
        include_str!("../tests/fixtures/whisper-large-v3-turbo/config.json");

    fn model_config() -> WhisperModelConfig {
        WhisperModelConfig::from_json_str(COMMITTED_CONFIG_JSON)
            .expect("the committed config parses")
    }

    #[test]
    fn committed_constants_have_the_specified_shapes() {
        let (window, window_shape) = parse_npy_f32(HANN_WINDOW_NPY);
        assert_eq!(window_shape, vec![WIN_LENGTH]);
        assert_eq!(window.len(), 400);

        let (filters, filter_shape) = parse_npy_f32(MEL_FILTERBANK_NPY);
        assert_eq!(filter_shape, vec![128, N_FFT_BINS]);
        assert_eq!(filters.len(), 128 * 201);
    }

    #[test]
    fn num_mel_bins_not_128_is_refused() {
        let device = Device::flex();
        let mut model = model_config();
        model.num_mel_bins = 80;
        let preprocessor = WhisperPreprocessorConfig { n_fft: 400 };
        let error = WhisperFrontend::new(&device, &model, &preprocessor)
            .expect_err("a config with 80 mel bins is refused");
        assert_eq!(
            error,
            FrontendError::MelBins {
                configured: 80,
                filterbank: [128, 201],
            }
        );
        let message = error.to_string();
        assert!(message.contains("num_mel_bins"), "{message}");
        assert!(message.contains("128 × 201"), "{message}");
        assert!(message.contains("80"), "{message}");
    }

    #[test]
    fn n_fft_not_400_is_refused() {
        let device = Device::flex();
        let model = model_config();
        let preprocessor = WhisperPreprocessorConfig { n_fft: 512 };
        let error = WhisperFrontend::new(&device, &model, &preprocessor)
            .expect_err("a preprocessor n_fft of 512 is refused");
        assert_eq!(
            error,
            FrontendError::Nfft {
                configured: 512,
                window: 400,
            }
        );
        let message = error.to_string();
        assert!(message.contains("n_fft"), "{message}");
        assert!(message.contains("400 samples"), "{message}");
        assert!(message.contains("512"), "{message}");
    }

    #[test]
    fn committed_record_builds_the_frontend() {
        let device = Device::flex();
        let model = model_config();
        let preprocessor = WhisperPreprocessorConfig { n_fft: 400 };
        WhisperFrontend::new(&device, &model, &preprocessor)
            .expect("the committed record builds the frontend");
    }
}
