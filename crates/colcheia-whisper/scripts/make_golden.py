#!/usr/bin/env python3
"""Generate the committed Whisper conformance golden fixture under `golden/`.

The fixture is the reference side of the encoder conformance harness (spec
`spec/m1-whisper-encoder.md` §6). It is generated once from the pinned
reference stack and committed; this script regenerates it byte-for-byte and
asserts every recorded sha256 on every run, so a drift in the environment or
the code is caught here rather than in the harness.

Tensors written (all little-endian, C order, `.npy`):

* ``mel_input_f16.npy``       — synthetic ``(1, 128, 3000)`` mel in F16; the
  encoder input. The reference runs on this exact array (cast up), so the
  candidate and the reference consume identical bytes.
* ``encoder_out_fp32.npy``    — the HF encoder at fp32 on ``mel.float()``
  ``(1, 1500, 1280)``; the reference.
* ``encoder_out_f16.npy``     — the HF encoder at F16 on ``mel.half()``; the
  tolerance baseline.
* ``waveform_f32.npy``        — synthetic ``(1, 480000)`` 16 kHz waveform.
* ``frontend_logmel_fp32.npy`` — ``WhisperFeatureExtractor`` at fp32 on the
  waveform; the frontend baseline.
* ``frontend_logmel_fp64.npy`` — the same extractor evaluated in float64; the
  frontend reference.

``PROVENANCE.json`` records the versions, the image digest, the model
revision, the seeds, the per-tensor device and the sha256 of every array.

Usage::

    WHISPER_CHECKPOINT=<dir> python3 scripts/make_golden.py [--out DIR] [--layers DIR]

``--out`` defaults to ``crates/colcheia-whisper/golden/``.
``--layers`` defaults to ``$CONFORM_LAYERS_DIR`` and must be outside the crate;
it stores per-layer arrays that are intentionally not committed.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import types
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForSpeechSeq2Seq, WhisperFeatureExtractor

# The pinned reference image and checkpoint revision (spec §6.1).
IMAGE_DIGEST = "sha256:f1c387503d65dd3974494a14d0705965eae9ea6823e376e0e414894523b3f697"
MODEL_REVISION = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"

MEL_SEED = 20261202
WAVEFORM_SEED = 20261202

N_MELS = 128
N_FRAMES = 3000
N_SAMPLES = 480000
ENCODER_POSITIONS = 1500
D_MODEL = 1280

CRATE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(CRATE_ROOT, "golden")

TENSORS = (
    "mel_input_f16.npy",
    "encoder_out_fp32.npy",
    "encoder_out_f16.npy",
    "waveform_f32.npy",
    "frontend_logmel_fp32.npy",
    "frontend_logmel_fp64.npy",
)


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save(out_dir: str, name: str, array: np.ndarray) -> str:
    path = os.path.join(out_dir, name)
    np.save(path, array)
    return sha256_file(path)


def capture_layer_outputs(encoder, mel: torch.Tensor, output_dir: str, dtype_name: str) -> dict[str, str]:
    """Save the stem output, each block output and final encoder output."""
    dtype_dir = Path(output_dir) / dtype_name
    dtype_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}

    def write(name: str, tensor: torch.Tensor) -> None:
        filename = f"{name}.npy"
        hashes[filename] = save(str(dtype_dir), filename, tensor.detach().cpu().numpy())

    def save_initial(_module, args) -> None:
        write("hidden_00", args[0])

    def save_block(index: int):
        def hook(_module, _args, output) -> None:
            write(f"hidden_{index + 1:02d}", output[0])

        return hook

    handles = [encoder.layers[0].register_forward_pre_hook(save_initial)]
    handles.extend(
        layer.register_forward_hook(save_block(index))
        for index, layer in enumerate(encoder.layers)
    )
    try:
        with torch.no_grad():
            output = encoder(mel, output_hidden_states=True)
        write("last_hidden_state", output.last_hidden_state)
        del output
        gc.collect()
    finally:
        for handle in handles:
            handle.remove()

    expected = {f"hidden_{index:02d}.npy" for index in range(len(encoder.layers) + 1)}
    expected.add("last_hidden_state.npy")
    if hashes.keys() != expected:
        raise RuntimeError(f"encoder layer capture incomplete: {sorted(hashes)}")
    return hashes


def build_mel(seed: int) -> torch.Tensor:
    """A synthetic ``(1, 128, 3000)`` mel in F16 from a fixed seed."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(1, N_MELS, N_FRAMES, generator=generator).to(torch.float16)


def build_waveform(seed: int) -> np.ndarray:
    """A synthetic ``(1, 480000)`` 16 kHz waveform in f32 from a fixed seed."""
    rng = np.random.RandomState(seed)
    return rng.standard_normal((1, N_SAMPLES)).astype(np.float32)


def load_encoder(checkpoint_dir: str, dtype: torch.dtype):
    """The HF encoder at ``dtype`` (spec §6.1; ``get_encoder`` at 4.57.3)."""
    model = AutoModelForSpeechSeq2Seq.from_pretrained(checkpoint_dir, dtype=dtype)
    return model.get_encoder()


def _torch_extract_fbank_features_f64(self, waveform: np.ndarray, device: str = "cpu") -> np.ndarray:
    """``WhisperFeatureExtractor._torch_extract_fbank_features`` in float64.

    transformers 4.57.3 hardcodes ``torch.float32`` in that method
    (``feature_extraction_whisper.py`` lines 143 and 155) and exposes no
    ``torch_dtype`` argument, so the fp64 reference is the same pipeline
    evaluated in float64 rather than a different extractor entry point.
    """
    waveform = torch.from_numpy(waveform).to(device, torch.float64)
    window = torch.hann_window(self.n_fft, device=device, dtype=torch.float64)
    stft = torch.stft(
        waveform, self.n_fft, self.hop_length, window=window, return_complex=True
    )
    magnitudes = stft[..., :-1].abs() ** 2
    mel_filters = torch.from_numpy(self.mel_filters).to(device, torch.float64)
    mel_spec = mel_filters.T @ magnitudes
    log_spec = torch.clamp(mel_spec, min=1e-10).log10()
    if waveform.dim() == 2:
        max_val = log_spec.max(dim=2, keepdim=True)[0].max(dim=1, keepdim=True)[0]
        log_spec = torch.maximum(log_spec, max_val - 8.0)
    else:
        log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    if device != "cpu":
        log_spec = log_spec.detach().cpu()
    return log_spec.numpy()


def extract_logmel_fp64(extractor: WhisperFeatureExtractor, waveform: np.ndarray) -> np.ndarray:
    """Run the extractor's own ``__call__`` with its torch path in float64.

    The fp32 call must already have run; this patches the extractor in place
    and re-runs it, so the padding, truncation and normalization are the
    extractor's own.
    """
    extractor._torch_extract_fbank_features = types.MethodType(
        _torch_extract_fbank_features_f64, extractor
    )
    features = extractor(waveform, sampling_rate=16000, return_tensors="np")
    return features["input_features"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument(
        "--layers",
        default=os.environ.get("CONFORM_LAYERS_DIR"),
        help="write non-committed per-layer arrays under this directory (default: $CONFORM_LAYERS_DIR)",
    )

    parser.add_argument(
        "--checkpoint",
        default=os.environ.get("WHISPER_CHECKPOINT"),
        help="checkpoint directory (default: $WHISPER_CHECKPOINT)",
    )
    args = parser.parse_args()
    if not args.checkpoint:
        raise SystemExit("set WHISPER_CHECKPOINT to the checkpoint directory")
    if args.layers:
        layer_path = Path(args.layers).resolve()
        crate_path = Path(CRATE_ROOT).resolve()
        if layer_path == crate_path or crate_path in layer_path.parents:
            raise SystemExit("--layers must be outside the crate")
        layer_path.mkdir(parents=True, exist_ok=True)

    os.makedirs(args.out, exist_ok=True)
    torch.use_deterministic_algorithms(True)

    # 1. The synthetic mel, in F16. The reference consumes this exact array.
    mel = build_mel(MEL_SEED)
    hashes = {"mel_input_f16.npy": save(args.out, "mel_input_f16.npy", mel.numpy())}
    mel_loaded = torch.from_numpy(np.load(os.path.join(args.out, "mel_input_f16.npy")))

    # 2. The fp32 reference and 3. the F16 baseline, both on the loaded bytes.
    encoder_fp32 = load_encoder(args.checkpoint, torch.float32)
    layer_hashes: dict[str, dict[str, str]] = {}
    if args.layers:
        layer_hashes["fp32"] = capture_layer_outputs(
            encoder_fp32, mel_loaded.float(), args.layers, "fp32"
        )
        reference = np.load(os.path.join(args.layers, "fp32", "last_hidden_state.npy"))
    else:
        with torch.no_grad():
            reference = encoder_fp32(mel_loaded.float()).last_hidden_state.numpy()
    hashes["encoder_out_fp32.npy"] = save(
        args.out, "encoder_out_fp32.npy", reference
    )
    del encoder_fp32
    gc.collect()

    encoder_f16 = load_encoder(args.checkpoint, torch.float16)
    if args.layers:
        layer_hashes["f16"] = capture_layer_outputs(
            encoder_f16, mel_loaded.half(), args.layers, "f16"
        )
        baseline = np.load(os.path.join(args.layers, "f16", "last_hidden_state.npy"))
    else:
        with torch.no_grad():
            baseline = encoder_f16(mel_loaded.half()).last_hidden_state.numpy()
    hashes["encoder_out_f16.npy"] = save(
        args.out, "encoder_out_f16.npy", baseline
    )
    del encoder_f16
    gc.collect()

    # 4. The synthetic waveform and 5-6. the frontend reference and baseline.
    waveform = build_waveform(WAVEFORM_SEED)
    hashes["waveform_f32.npy"] = save(args.out, "waveform_f32.npy", waveform)

    extractor = WhisperFeatureExtractor.from_pretrained(args.checkpoint)
    frontend_fp32 = extractor(waveform[0], sampling_rate=16000, return_tensors="np")[
        "input_features"
    ]
    hashes["frontend_logmel_fp32.npy"] = save(
        args.out, "frontend_logmel_fp32.npy", frontend_fp32
    )
    frontend_fp64 = extract_logmel_fp64(extractor, waveform[0])
    hashes["frontend_logmel_fp64.npy"] = save(
        args.out, "frontend_logmel_fp64.npy", frontend_fp64
    )

    provenance = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "image_digest": IMAGE_DIGEST,
        "model_revision": MODEL_REVISION,
        "seeds": {"mel": MEL_SEED, "waveform": WAVEFORM_SEED},
        "devices": {name: "cpu" for name in TENSORS},
        "sha256": hashes,
    }

    if args.layers:
        layer_provenance = {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "image_digest": IMAGE_DIGEST,
            "model_revision": MODEL_REVISION,
            "input_sha256": hashes["mel_input_f16.npy"],
            "generation_command": "WHISPER_CHECKPOINT=<checkpoint> "
            "CONFORM_LAYERS_DIR=<host-scratch-dir> "
            "python3 scripts/make_golden.py --layers <host-scratch-dir>",
            "sha256": layer_hashes,
        }
        layer_provenance_path = os.path.join(args.layers, "PROVENANCE.json")
        if os.path.exists(layer_provenance_path):
            with open(layer_provenance_path, encoding="utf-8") as handle:
                recorded_layers = json.load(handle)
            keys = (
                "torch",
                "transformers",
                "numpy",
                "image_digest",
                "model_revision",
                "input_sha256",
                "generation_command",
            )
            for key in keys:
                if recorded_layers.get(key) != layer_provenance[key]:
                    raise SystemExit(
                        f"regeneration changed layer {key}: {layer_provenance[key]!r} != {recorded_layers.get(key)!r}"
                    )
            if recorded_layers.get("sha256") != layer_hashes:
                raise SystemExit("regeneration changed one or more per-layer sha256 values")
            print("regeneration reproduced every per-layer sha256")
        else:
            with open(layer_provenance_path, "w", encoding="utf-8") as handle:
                json.dump(layer_provenance, handle, indent=2, sort_keys=True)
                handle.write("\n")
        for dtype_name, tensors in layer_hashes.items():
            for name, digest in tensors.items():
                print(f"{dtype_name}/{name} {digest}")


    provenance_path = os.path.join(args.out, "PROVENANCE.json")
    if os.path.exists(provenance_path):
        with open(provenance_path, encoding="utf-8") as handle:
            recorded = json.load(handle)
        for key in ("torch", "transformers", "numpy", "image_digest", "model_revision"):
            if recorded.get(key) != provenance[key]:
                raise SystemExit(
                    f"regeneration changed {key}: {provenance[key]!r} != {recorded.get(key)!r}"
                )
        for name in TENSORS:
            if recorded["sha256"].get(name) != hashes[name]:
                raise SystemExit(
                    f"regeneration changed {name}: {hashes[name]} != {recorded['sha256'].get(name)}"
                )
        print("regeneration reproduced every recorded sha256")
    else:
        with open(provenance_path, "w", encoding="utf-8") as handle:
            json.dump(provenance, handle, indent=2, sort_keys=True)
            handle.write("\n")

    for name in TENSORS:
        print(f"{name} {hashes[name]}")


if __name__ == "__main__":
    main()
