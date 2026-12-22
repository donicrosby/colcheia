#!/usr/bin/env python3
"""Generate the Whisper frontend constants committed under `frontend/`.

Two arrays are written as `.npy` (little-endian float32, C order):

* ``hann_window_400.npy`` — the periodic 400-sample Hann window used by the
  reference frontend (``torch.hann_window(400)``, ``periodic=True``), the
  window the Whisper STFT applies.
* ``mel_filterbank_128x201.npy`` — the ``(128, 201)`` slaney mel filterbank on
  the 400-point grid (``n_fft // 2 + 1 = 201`` bins). Whisper checkpoints do
  not ship the filterbank; it is the Hugging Face ``WhisperFeatureExtractor``'s
  slaney filterbank (``norm="slaney"``, ``mel_scale="slaney"``, 0–8000 Hz,
  16 kHz), reimplemented here so the array is reproducible from numpy alone.

The Rust crate embeds the output with ``include_bytes!`` and parses it with a
dependency-free reader (``crates/colcheia-audio-frontend/src/features.rs``);
it reads no file at runtime.

Usage::

    python3 crates/colcheia-audio-frontend/scripts/make_frontend_constants.py [--out DIR]

``--out`` defaults to ``crates/colcheia-audio-frontend/frontend/`` so a plain
run regenerates the committed arrays byte-for-byte.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

SAMPLE_RATE = 16000
N_FFT = 400
WIN_LENGTH = 400
N_MELS = 128
N_FREQS = N_FFT // 2 + 1  # 201
FMIN = 0.0
FMAX = SAMPLE_RATE / 2  # 8000

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(REPO_ROOT, "crates", "colcheia-whisper", "frontend")

HANN_WINDOW_NAME = "hann_window_400.npy"
MEL_FILTERBANK_NAME = "mel_filterbank_128x201.npy"


def hann_window(n: int = WIN_LENGTH) -> np.ndarray:
    """Periodic Hann window, matching ``torch.hann_window(n)`` (denominator n)."""
    index = np.arange(n, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * index / n)).astype(np.float32)


def _hz_to_mel_slaney(frequency: np.ndarray) -> np.ndarray:
    """librosa slaney mel scale (``htk=False``)."""
    frequency = np.asarray(frequency, dtype=np.float64)
    f_min, f_sp = 0.0, 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(
        frequency < min_log_hz,
        (frequency - f_min) / f_sp,
        min_log_mel + np.log(np.maximum(frequency, 1e-12) / min_log_hz) / logstep,
    )


def _mel_to_hz_slaney(mel: np.ndarray) -> np.ndarray:
    """Inverse of :func:`_hz_to_mel_slaney`."""
    mel = np.asarray(mel, dtype=np.float64)
    f_min, f_sp = 0.0, 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(
        mel < min_log_mel,
        f_min + f_sp * mel,
        min_log_hz * np.exp(logstep * (mel - min_log_mel)),
    )


def mel_filterbank(
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = FMIN,
    fmax: float = FMAX,
) -> np.ndarray:
    """Slaney-normalized mel filterbank, ``(n_mels, n_fft // 2 + 1)``.

    ``librosa.filters.mel`` with ``htk=False, norm="slaney"``, the scale the
    Whisper ``WhisperFeatureExtractor`` uses.
    """
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    mel_f = _mel_to_hz_slaney(
        np.linspace(_hz_to_mel_slaney(fmin), _hz_to_mel_slaney(fmax), n_mels + 2)
    )
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fft_freqs[None, :]
    weights = np.zeros((n_mels, len(fft_freqs)), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, None]
    return np.ascontiguousarray(weights, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT,
        help="output directory (default: crates/colcheia-whisper/frontend/)",
    )
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    window = hann_window()
    filters = mel_filterbank()
    assert window.shape == (WIN_LENGTH,), window.shape
    assert filters.shape == (N_MELS, N_FREQS), filters.shape

    window_path = os.path.join(args.out, HANN_WINDOW_NAME)
    filters_path = os.path.join(args.out, MEL_FILTERBANK_NAME)
    np.save(window_path, window)
    np.save(filters_path, filters)

    print(f"wrote {window_path} {window.shape} {window.dtype}")
    print(f"wrote {filters_path} {filters.shape} {filters.dtype}")


if __name__ == "__main__":
    main()
