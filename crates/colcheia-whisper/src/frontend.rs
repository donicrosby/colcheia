//! The Whisper log-mel frontend: audio in, log-mel out (spec §4.1).
//!
//! The pipeline is f32 throughout — the sole exception to the engine's F16
//! policy (spec §3) — and the result is cast to F16 at the output boundary.
//! It mirrors the reference pipeline the engine's Whisper STFT cell runs at
//! the pinned dependency versions (spec §4.1); the cell passed parity against
//! the torch reference (RFE 3.830e-07).
//!
//! Audio shorter than the preprocessor record's `n_samples` is zero-padded on
//! the right to that many samples before the STFT, as the reference pads the
//! waveform (`models/whisper/feature_extraction_whisper.py:295-302,314-319` at
//! transformers 4.57.3 in the pinned reference image); audio longer than
//! `n_samples` is refused before any STFT runs.
//!
//! Both tensors the frontend embeds are created with an explicit F32 dtype,
//! whatever the device's default float dtype is: a tensor created without a
//! dtype takes the device settings' `float_dtype` at the burn pin
//! (`crates/burn-tensor/src/tensor/api/options.rs`, `resolve_dtype`), and the
//! long-form path configures the device to F16 for the checkpoint.

use std::fmt;

use burn::module::Module;
use burn::signal::{stft, StftOptions};
use burn::tensor::ops::PadMode;
use burn::tensor::{DType, Device, Tensor, TensorData};

/// The 400-sample Hann window, committed for reproducibility by
/// `colcheia-whisper/scripts/make_frontend_constants.py`.
const HANN_WINDOW_NPY: &[u8] = include_bytes!("../frontend/hann_window_400.npy");

/// The `(128, 201)` slaney mel filterbank, committed for reproducibility by
/// `colcheia-whisper/scripts/make_frontend_constants.py`. Whisper checkpoints do not ship the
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
    /// The waveform is longer than the preprocessor record's sample window.
    Samples {
        /// The preprocessor record's `n_samples`.
        limit: usize,
        /// The waveform's sample count.
        got: usize,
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
            Self::Samples { limit, got } => write!(
                f,
                "audio: the waveform holds {got} samples, but the preprocessor record's n_samples bounds it at {limit}"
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
    /// The 400-sample Hann window, f32, embedded from the committed `.npy`.
    pub hann_window: Tensor<1>,
    /// The preprocessor record's sample window: waveforms are zero-padded on
    /// the right to this many samples before the STFT.
    pub n_samples: usize,
}

impl WhisperFrontend {
    /// Build the frontend, embedding the committed window and filterbank and
    /// cross-checking the caller's `num_mel_bins` and `n_fft` against the
    /// embedded arrays.
    ///
    /// Both tensors are created in F32 explicitly, whatever the device's
    /// default float dtype is: the frontend computes in F32 (spec §3), and the
    /// device settings' `float_dtype` resolves every creation without an
    /// explicit dtype (burn pin `b4c723732`, `tensor/api/options.rs`).
    ///
    /// # Errors
    ///
    /// Returns [`FrontendError::MelBins`] when `num_mel_bins` does
    /// not match the embedded filterbank's first dimension, and
    /// [`FrontendError::Nfft`] when `n_fft` does not
    /// match the embedded window length.
    pub fn new(
        device: &Device,
        num_mel_bins: u32,
        n_fft: u32,
        n_samples: u32,
    ) -> Result<Self, FrontendError> {
        if n_fft as usize != N_FFT {
            return Err(FrontendError::Nfft {
                configured: n_fft,
                window: WIN_LENGTH,
            });
        }
        let (values, shape) = parse_npy_f32(MEL_FILTERBANK_NPY);
        let filterbank = [shape[0], shape[1]];
        if num_mel_bins as usize != filterbank[0] {
            return Err(FrontendError::MelBins {
                configured: num_mel_bins,
                filterbank,
            });
        }
        assert_eq!(shape, vec![filterbank[0], N_FFT_BINS], "filterbank shape");
        let mel_filters =
            Tensor::from_data(TensorData::new(values, filterbank), (device, DType::F32));

        let (window_values, window_shape) = parse_npy_f32(HANN_WINDOW_NPY);
        assert_eq!(window_shape, vec![WIN_LENGTH], "hann window shape");
        let hann_window = Tensor::from_data(
            TensorData::new(window_values, [WIN_LENGTH]),
            (device, DType::F32),
        );

        Ok(Self {
            mel_filters,
            hann_window,
            n_samples: n_samples as usize,
        })
    }

    /// Raw audio `(batch, samples)` at 16 kHz -> log-mel `(batch, 128, 3000)`
    /// in F16 (spec §4.1).
    ///
    /// # Errors
    ///
    /// As [`Self::log_mel_f32`].
    pub fn forward(&self, audio: Tensor<2>) -> Result<Tensor<3>, FrontendError> {
        Ok(self.log_mel_f32(audio)?.cast(DType::F16))
    }

    /// Prepare one window's waveform for the fixed-shape front-end input.
    ///
    /// `audio` is the window's speech chunks concatenated in order. A window
    /// longer than the preprocessor record's `n_samples` is refused; a shorter
    /// one is zero-padded on the right to that many samples. Every prepared
    /// waveform therefore has the record's sample window as its extent, and
    /// both the padding and the refusal happen on the host, before any device
    /// tensor exists.
    ///
    /// # Errors
    ///
    /// Returns [`FrontendError::Samples`] when the window holds more samples
    /// than `n_samples`.
    pub fn prepare_window(&self, mut audio: Vec<f32>) -> Result<Vec<f32>, FrontendError> {
        if audio.len() > self.n_samples {
            return Err(FrontendError::Samples {
                limit: self.n_samples,
                got: audio.len(),
            });
        }
        audio.resize(self.n_samples, 0.0);
        Ok(audio)
    }

    /// Raw audio -> log-mel in f32, before the F16 output cast.
    ///
    /// This is the precision class the frontend conformance sub-test compares
    /// against the torch fp64 reference (spec §6.2); [`Self::forward`] is this
    /// pipeline followed by the boundary cast to F16 (spec §3).
    ///
    /// Audio shorter than the preprocessor record's `n_samples` is zero-padded
    /// on the right to that many samples before the STFT — the reference pads
    /// the WAVEFORM, not the log-mel
    /// (`models/whisper/feature_extraction_whisper.py:295-302,314-319` at
    /// transformers 4.57.3 in the pinned reference image) — and audio longer
    /// than `n_samples` is refused before the STFT call.
    ///
    /// # Errors
    ///
    /// Returns [`FrontendError::Samples`] when the waveform holds more samples
    /// than the record's `n_samples`.
    pub fn log_mel_f32(&self, audio: Tensor<2>) -> Result<Tensor<3>, FrontendError> {
        let [_, samples] = audio.dims();

        // The reference pads each waveform to `n_samples` and truncates longer
        // input to it; the engine refuses the longer input instead of silently
        // decoding a cut window.
        if samples > self.n_samples {
            return Err(FrontendError::Samples {
                limit: self.n_samples,
                got: samples,
            });
        }
        let audio = if samples < self.n_samples {
            audio.pad([(0usize, self.n_samples - samples)], PadMode::Constant(0.0))
        } else {
            audio
        };

        // The frontend computes in f32 (spec §3).
        let audio = audio.cast(DType::F32);

        // The window is embedded by `new` in F32, like the filterbank.
        let window = self.hann_window.clone();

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
        Ok((log + 4.0) / 4.0)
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

    /// The committed thirty-second waveform, `[1, 480000]` f32 (sha256
    /// `81f72d03ed280f4b0d04b0ce0ec2cf434847a7f61bfcf2d3e97fdc6cbd4bc61f`).
    const COMMITTED_WAVEFORM_NPY: &[u8] =
        include_bytes!("../../colcheia-whisper-harness/golden/waveform_f32.npy");

    fn frontend() -> WhisperFrontend {
        WhisperFrontend::new(&Device::flex(), 128, 400, 480_000)
            .expect("the embedded arrays serve the standard window")
    }

    fn committed_waveform() -> Vec<f32> {
        let (values, shape) = parse_npy_f32(COMMITTED_WAVEFORM_NPY);
        assert_eq!(shape, vec![1, 480_000], "the waveform's committed shape");
        values
    }

    fn audio_tensor(samples: Vec<f32>, device: &Device) -> Tensor<2> {
        let count = samples.len();
        Tensor::<2>::from_data(TensorData::new(samples, [1, count]), (device, DType::F32))
    }

    /// The mel as `[frames][bins]` rows in f32: the tensor is
    /// `(batch, bins, frames)`, so a frame's bins are strided by the frame
    /// count.
    fn mel_rows(mel: Tensor<3>) -> (Vec<usize>, Vec<Vec<f32>>) {
        let dims = mel.dims().to_vec();
        let values = mel
            .into_data()
            .try_to_vec_as::<f32>()
            .expect("the mel reads back as f32");
        let bins = dims[1];
        let frames = dims[2];
        let mut rows: Vec<Vec<f32>> = vec![Vec::with_capacity(bins); frames];
        for bin in 0..bins {
            for (frame, row) in rows.iter_mut().enumerate() {
                row.push(values[bin * frames + frame]);
            }
        }
        (dims, rows)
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
        let error =
            WhisperFrontend::new(&device, 80, 400, 480_000).expect_err("80 mel bins is refused");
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
        let error = WhisperFrontend::new(&device, 128, 512, 480_000)
            .expect_err("an n_fft of 512 is refused");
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

    /// A waveform shorter than the record's sample window is padded on the
    /// right before the STFT: the first 96 000 samples of the committed
    /// waveform give the whole three-thousand-frame log-mel, and every frame
    /// from index 700 on is the reference's silence floor — the output's
    /// greatest value less 2, the content maximum less eight decibels before
    /// the `(x + 4) / 4` normalization
    /// (`models/whisper/feature_extraction_whisper.py:158-164` at transformers
    /// 4.57.3 in the pinned reference image) — which is not zero.
    ///
    /// Arithmetic: frame k covers samples `160k − 200 .. 160k + 200`; the
    /// 96 000-sample content ends there, so frames from 602 on see only zeros
    /// and the test's frames from 700 on are all inside the padded region
    /// (`3000 − 700 = 2300` frames).
    #[test]
    fn padding_a_short_waveform_yields_the_whole_log_mel() {
        let device = Device::flex();
        let frontend = frontend();
        let short: Vec<f32> = committed_waveform()[..96_000].to_vec();
        let (dims, rows) = mel_rows(
            frontend
                .log_mel_f32(audio_tensor(short, &device))
                .expect("the short waveform runs"),
        );

        assert_eq!(dims, vec![1, 128, 3000], "the whole log-mel's shape");
        let floor = rows[700][0];
        for (index, row) in rows.iter().enumerate().skip(700) {
            for &value in row {
                assert_eq!(
                    value.to_bits(),
                    floor.to_bits(),
                    "frame {index} is not bitwise the padding constant"
                );
            }
        }
        assert_ne!(
            floor, 0.0,
            "the padding region is the silence floor, not zero"
        );
        let content_max = rows
            .iter()
            .flat_map(|row| row.iter().copied())
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            (floor - (content_max - 2.0)).abs() <= 1e-6,
            "the padding constant {} tracks the content maximum {} less 2",
            floor,
            content_max
        );
    }

    /// The padding constant tracks the content: halving the waveform's
    /// amplitude quarters the mel power, so the floor drops by
    /// `log10(0.25) / 4` after the normalization, for either scale.
    #[test]
    fn the_padding_floor_tracks_the_content_scale() {
        let device = Device::flex();
        let frontend = frontend();
        let short: Vec<f32> = committed_waveform()[..96_000].to_vec();
        let halved: Vec<f32> = short.iter().map(|value| value * 0.5).collect();
        let (_, plain) = mel_rows(
            frontend
                .log_mel_f32(audio_tensor(short, &device))
                .expect("the short waveform runs"),
        );
        let (_, scaled) = mel_rows(
            frontend
                .log_mel_f32(audio_tensor(halved, &device))
                .expect("the halved waveform runs"),
        );

        let plain_floor = plain[700][0];
        let scaled_floor = scaled[700][0];
        let expected = plain_floor + 0.25_f64.log10() as f32 / 4.0;
        assert!(
            (scaled_floor - expected).abs() <= 1e-6,
            "the halved floor {scaled_floor} is {expected} (log10(0.25) / 4 below {plain_floor})"
        );
    }

    /// A waveform longer than the record's sample window is refused before any
    /// STFT runs; the refusal names the bound and the length given.
    #[test]
    fn audio_longer_than_the_sample_window_is_refused() {
        let device = Device::flex();
        let frontend = frontend();
        let over_long = vec![0.0_f32; 480_001];
        let error = frontend
            .log_mel_f32(audio_tensor(over_long, &device))
            .expect_err("a waveform over the sample window is refused");
        assert_eq!(
            error,
            FrontendError::Samples {
                limit: 480_000,
                got: 480_001,
            }
        );
        let message = error.to_string();
        assert!(message.contains("480001"), "{message}");
        assert!(message.contains("480000"), "{message}");
    }

    /// A one-sample window is prepared on the host: the sample stays first
    /// and every sample up to the record's sample window is zero.
    #[test]
    fn a_one_sample_window_is_padded_to_the_sample_window() {
        let frontend = frontend();
        let prepared = frontend
            .prepare_window(vec![0.25])
            .expect("a one-sample window is prepared");
        assert_eq!(prepared.len(), 480_000, "the prepared window's extent");
        assert_eq!(prepared[0], 0.25, "the window's one sample");
        assert!(
            prepared[1..].iter().all(|&sample| sample == 0.0),
            "every sample after the window's own is zero"
        );
    }

    /// A short window keeps its samples and is zero-padded on the host to the
    /// record's sample window.
    #[test]
    fn a_short_window_is_zero_padded_to_the_sample_window() {
        let frontend = frontend();
        let window: Vec<f32> = committed_waveform()[..96_000].to_vec();
        let prepared = frontend
            .prepare_window(window.clone())
            .expect("a short window is prepared");
        assert_eq!(prepared.len(), 480_000, "the prepared window's extent");
        assert_eq!(&prepared[..96_000], &window[..], "the window's samples");
        assert!(
            prepared[96_000..].iter().all(|&sample| sample == 0.0),
            "the padding after the window is zero"
        );
    }

    /// A window at the record's sample window is prepared unchanged: no
    /// padding is appended to a window that fills the extent.
    #[test]
    fn a_window_at_the_configured_maximum_is_prepared_unchanged() {
        let frontend = frontend();
        let window = committed_waveform();
        let prepared = frontend
            .prepare_window(window.clone())
            .expect("a full window is prepared");
        assert_eq!(prepared, window, "the full window is prepared unchanged");
    }

    /// A window longer than the record's sample window is refused on the host
    /// before any device tensor exists; the refusal names the bound and the
    /// length given.
    #[test]
    fn a_window_over_the_configured_maximum_is_refused() {
        let frontend = frontend();
        let error = match frontend.prepare_window(vec![0.0_f32; 480_001]) {
            Ok(_) => panic!("a window over the sample window is refused"),
            Err(error) => error,
        };
        assert_eq!(
            error,
            FrontendError::Samples {
                limit: 480_000,
                got: 480_001,
            }
        );
        let message = error.to_string();
        assert!(message.contains("480001"), "{message}");
        assert!(message.contains("480000"), "{message}");
    }

    /// The thirty-second path is unchanged: the committed 480 000-sample
    /// waveform's `log_mel_f32` and `forward` bytes hash to the digests
    /// measured at the base commit `33538b44f495a6d2512865f6b0da2f9da5b61977`
    /// in two separate runs of the pinned build image, which agreed bitwise.
    /// Padding to 480 000 is a no-op on this input, so the padded path must
    /// produce the unpadded pipeline's bytes exactly.
    #[test]
    fn the_thirty_second_path_is_byte_identical_to_the_unpadded_pipeline() {
        let device = Device::flex();
        let frontend = frontend();
        let audio = audio_tensor(committed_waveform(), &device);

        let mel_data = frontend
            .log_mel_f32(audio.clone())
            .expect("the committed waveform runs")
            .into_data();
        let mel = mel_data.as_slice::<f32>().expect("f32 log-mel");
        let mel_bytes: Vec<u8> = mel.iter().flat_map(|value| value.to_le_bytes()).collect();
        assert_eq!(
            sha256_hex(&mel_bytes),
            "29f4e4731e666d00aaeeb223b2b176b33d5d4830dec217687c07089aa7fde981",
            "log_mel_f32's f32 bytes on the committed waveform"
        );

        let out_data = frontend
            .forward(audio)
            .expect("the committed waveform runs")
            .into_data();
        assert_eq!(out_data.dtype(), DType::F16, "the forward cast is F16");
        let out = out_data.as_slice::<f16>().expect("f16 log-mel");
        let out_bytes: Vec<u8> = out
            .iter()
            .flat_map(|value| value.to_bits().to_le_bytes())
            .collect();
        assert_eq!(
            sha256_hex(&out_bytes),
            "e408a36d1d6dceda2cd9256b28e32dea5155b25571c9ac98cee22703fd484f4f",
            "forward's F16 bytes on the committed waveform"
        );
    }

    use burn::tensor::f16;

    /// The standard library's SHA-256 is not in scope; the digest test carries
    /// its own, as the windowing crate's golden test does.
    fn sha256_hex(data: &[u8]) -> String {
        const K: [u32; 64] = [
            0x428a_2f98,
            0x7137_4491,
            0xb5c0_fbcf,
            0xe9b5_dba5,
            0x3956_c25b,
            0x59f1_11f1,
            0x923f_82a4,
            0xab1c_5ed5,
            0xd807_aa98,
            0x1283_5b01,
            0x2431_85be,
            0x550c_7dc3,
            0x72be_5d74,
            0x80de_b1fe,
            0x9bdc_06a7,
            0xc19b_f174,
            0xe49b_69c1,
            0xefbe_4786,
            0x0fc1_9dc6,
            0x240c_a1cc,
            0x2de9_2c6f,
            0x4a74_84aa,
            0x5cb0_a9dc,
            0x76f9_88da,
            0x983e_5152,
            0xa831_c66d,
            0xb003_27c8,
            0xbf59_7fc7,
            0xc6e0_0bf3,
            0xd5a7_9147,
            0x06ca_6351,
            0x1429_2967,
            0x27b7_0a85,
            0x2e1b_2138,
            0x4d2c_6dfc,
            0x5338_0d13,
            0x650a_7354,
            0x766a_0abb,
            0x81c2_c92e,
            0x9272_2c85,
            0xa2bf_e8a1,
            0xa81a_664b,
            0xc24b_8b70,
            0xc76c_51a3,
            0xd192_e819,
            0xd699_0624,
            0xf40e_3585,
            0x106a_a070,
            0x19a4_c116,
            0x1e37_6c08,
            0x2748_774c,
            0x34b0_bcb5,
            0x391c_0cb3,
            0x4ed8_aa4a,
            0x5b9c_ca4f,
            0x682e_6ff3,
            0x748f_82ee,
            0x78a5_636f,
            0x84c8_7814,
            0x8cc7_0208,
            0x90be_fffa,
            0xa450_6ceb,
            0xbef9_a3f7,
            0xc671_78f2,
        ];
        let mut state: [u32; 8] = [
            0x6a09_e667,
            0xbb67_ae85,
            0x3c6e_f372,
            0xa54f_f53a,
            0x510e_527f,
            0x9b05_688c,
            0x1f83_d9ab,
            0x5be0_cd19,
        ];
        let mut message = data.to_vec();
        message.push(0x80);
        while message.len() % 64 != 56 {
            message.push(0);
        }
        message.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
        let (blocks, remainder) = message.as_chunks::<64>();
        assert!(remainder.is_empty(), "the padded message is whole blocks");
        for block in blocks {
            let mut words = [0u32; 64];
            for (index, word) in words.iter_mut().take(16).enumerate() {
                *word = u32::from_be_bytes([
                    block[4 * index],
                    block[4 * index + 1],
                    block[4 * index + 2],
                    block[4 * index + 3],
                ]);
            }
            for index in 16..64 {
                let s0 = words[index - 15].rotate_right(7)
                    ^ words[index - 15].rotate_right(18)
                    ^ (words[index - 15] >> 3);
                let s1 = words[index - 2].rotate_right(17)
                    ^ words[index - 2].rotate_right(19)
                    ^ (words[index - 2] >> 10);
                words[index] = words[index - 16]
                    .wrapping_add(s0)
                    .wrapping_add(words[index - 7])
                    .wrapping_add(s1);
            }
            let mut a = state[0];
            let mut b = state[1];
            let mut c = state[2];
            let mut d = state[3];
            let mut e = state[4];
            let mut f = state[5];
            let mut g = state[6];
            let mut h = state[7];
            for index in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let choose = (e & f) ^ ((!e) & g);
                let temp1 = h
                    .wrapping_add(s1)
                    .wrapping_add(choose)
                    .wrapping_add(K[index])
                    .wrapping_add(words[index]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let majority = (a & b) ^ (a & c) ^ (b & c);
                let temp2 = s0.wrapping_add(majority);
                h = g;
                g = f;
                f = e;
                e = d.wrapping_add(temp1);
                d = c;
                c = b;
                b = a;
                a = temp1.wrapping_add(temp2);
            }
            state[0] = state[0].wrapping_add(a);
            state[1] = state[1].wrapping_add(b);
            state[2] = state[2].wrapping_add(c);
            state[3] = state[3].wrapping_add(d);
            state[4] = state[4].wrapping_add(e);
            state[5] = state[5].wrapping_add(f);
            state[6] = state[6].wrapping_add(g);
            state[7] = state[7].wrapping_add(h);
        }
        state.iter().map(|word| format!("{word:08x}")).collect()
    }
}
