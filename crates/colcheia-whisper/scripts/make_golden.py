#!/usr/bin/env python3
"""Generate the committed Whisper conformance golden fixture under `golden/`.

The fixture is the reference side of the conformance harness
(`openspec/specs/conformance-harness/spec.md`). It is
generated once from the pinned reference stack and committed; this script
regenerates it byte-for-byte and asserts every recorded sha256 on every run, so a
drift in the environment or the code is caught here rather than in the harness.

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
* ``decoder_input_ids.npy``   — the forced prefix plus the first ten reference
  greedy tokens, ``(1, 14)`` int64; the teacher-forced decoder input.
* ``decoder_logits_fp32.npy`` — ``proj_out(decoder.last_hidden_state)`` at fp32
  on the forced token sequence, ``(1, 14, 51866)``; the reference.
* ``decoder_logits_f16.npy``  — the same at F16; the tolerance baseline.
* ``decoder_greedy_fp32.npy`` — the reference greedy tokens after the prefix at
  fp32 on the golden mel; the token-identity reference.
* ``decoder_greedy_f16.npy``  — the same at F16, reported beside the fp32 run
  and never gated.
* ``decoder_beam_w<W>_fp32.npy`` — the reference beam search's top's-beam
  post-prefix token ids at width ``W`` (int64); the beam token-identity
  reference. Committed at widths 5 and 2.
* ``decoder_beam_w<W>_score_fp32.npy`` — the top beam's normalized sequence
  score at width ``W`` (one-element float32).

``PROVENANCE.json`` records the versions, the image digest, the model revision,
``config_sha256`` (the checkpoint's ``config.json``, which the harness's drift
guard compares against), the seeds, the per-tensor device, the sha256 of every
array, and the decoder's forced prefix, suppression lists and greedy lengths.

Usage::

    WHISPER_CHECKPOINT=<dir> python3 scripts/make_golden.py [--out DIR] [--layers DIR] [--width N ...]

``--out`` defaults to ``crates/colcheia-whisper/golden/``.
``--layers`` defaults to ``$CONFORM_LAYERS_DIR`` and must be outside the crate;
it stores per-layer arrays that are intentionally not committed.
``--width`` names the beam reference widths (default: the committed widths
5 and 2). The beam decode runs the reference's ``generate`` at fp32 with the
encoder output computed once per input and handed to every decode; a plain
run regenerates and asserts the committed widths.

Voice fixtures::

    WHISPER_CHECKPOINT=<dir> python3 scripts/make_golden.py --voice <fixture> [--out DIR] [--width N ...]

``--voice`` regenerates one fixture under ``golden/voice/<fixture>/`` from its
committed audio and transcript (the inputs): it derives the frontend mel and
the two greedy-id arrays, runs the acceptance rule on the fp32 decode's text,
and populates the provenance ``voice`` entry on the first run or asserts every
recorded hash and figure on later runs, stopping on drift. The root set's
command and behaviour are unchanged.

The voice path also commits the reference's timestamped greedy decode: on the
set's whole committed audio it writes ``decoder_timestamped_fp32.npy`` (the
post-prefix ids, the end token included when emitted) and
``decoder_timestamped_segments.json`` (the paired segments); from the
windowing goldens' committed chunk list and window records it cuts each
window's audio out of that crate's committed input and writes
``decoder_timestamped_windows.json`` (per window: the cut's chunk bounds, the
ids, the stop reason and the paired segments with window-relative times). The
window set also commits ``waveform_f32.npy`` and the two frontend log-mel
arrays, the inputs of the short-frontend comparison. The restored-times file
(``decoder_timestamped_windows_restored.json``) is the baseline image's
output, written by ``scripts/golden_voice_restore.py``; until that step has
run the file is absent and unrecorded, and the run after it records and
asserts its hash.

Hand-off check::

    WHISPER_CHECKPOINT=<dir> python3 scripts/make_golden.py --beam-handoff-check [--width N] [--out DIR]

Runs the beam reference one input (the golden mel) at one width both ways —
mel features in, and the encoder output handed to the call — and requires the
top beam's ids and its score to be byte-identical. Exits nonzero on a
difference.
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

import golden_voice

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
DECODER_VOCAB = 51866

# Forced English transcription without timestamps (spec m2.1 §7.1): <|startoftranscript|>,
# <|en|>, <|transcribe|>, <|notimestamps|>. Asserted against the reference's own
# generate output, whose first four tokens are these prefix tokens.
DECODER_PREFIX = [50258, 50259, 50360, 50364]
DECODER_TARGET_TOKENS = 10
DECODER_MAX_POSITIONS = 448
DECODER_EOS = 50257
DECODER_CHECK_TOKENS = 32

CRATE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(CRATE_ROOT, "golden")

TENSORS = (
    "mel_input_f16.npy",
    "encoder_out_fp32.npy",
    "encoder_out_f16.npy",
    "waveform_f32.npy",
    "frontend_logmel_fp32.npy",
    "frontend_logmel_fp64.npy",
    "decoder_input_ids.npy",
    "decoder_logits_fp32.npy",
    "decoder_logits_f16.npy",
    "decoder_greedy_fp32.npy",
    "decoder_greedy_f16.npy",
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


def load_model(checkpoint_dir: str, dtype: torch.dtype):
    """The full HF model at ``dtype`` (its decoder and tied output head)."""
    return AutoModelForSpeechSeq2Seq.from_pretrained(checkpoint_dir, dtype=dtype)


def load_encoder(checkpoint_dir: str, dtype: torch.dtype):
    """The HF encoder at ``dtype`` (spec §6.1; ``get_encoder`` at 4.57.3)."""
    return load_model(checkpoint_dir, dtype).get_encoder()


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


def suppression_lists(model) -> tuple[list[int], list[int]]:
    """The reference's effective suppression lists (spec §7.1)."""
    generation = model.generation_config
    return (
        sorted(set(int(token) for token in generation.suppress_tokens)),
        [int(token) for token in generation.begin_suppress_tokens],
    )


def greedy_decode(model, encoder_hidden_states: torch.Tensor) -> list[int]:
    """The reference greedy decode with its own suppression rules (spec §7.1).

    Each step is the model's decoder forward over one token through its KV cache,
    then the reference's suppression (always ``suppress_tokens``; ``begin_suppress_tokens``
    at the first step) and an argmax. This is the rule ``generate`` applies for
    short-form transcription without timestamps, asserted against ``generate`` in
    :func:`decoder_golden`.
    """
    suppress, begin_suppress = suppression_lists(model)
    past = None

    def step(ids: list[int], past):
        output = model.model.decoder(
            input_ids=torch.tensor([ids], dtype=torch.long),
            encoder_hidden_states=encoder_hidden_states,
            past_key_values=past,
            use_cache=True,
        )
        return model.proj_out(output.last_hidden_state)[:, -1, :], output.past_key_values

    def pick(logits, first: bool) -> int:
        for token in suppress:
            logits[0, token] = float("-inf")
        if first:
            for token in begin_suppress:
                logits[0, token] = float("-inf")
        return int(torch.argmax(logits[0]).item())

    with torch.no_grad():
        logits, past = step(DECODER_PREFIX, None)
        generated = [pick(logits, True)]
        while generated[-1] != DECODER_EOS and len(generated) + len(DECODER_PREFIX) < DECODER_MAX_POSITIONS:
            logits, past = step([generated[-1]], past)
            generated.append(pick(logits, False))
    return generated


# The golden mel's name in the provenance's beam section; the voice fixtures
# are named by their fixture name.
BEAM_ROOT_INPUT = "golden-mel"


def run_beam_generate(model, features, encoder_hidden_states, width: int):
    """Run the reference's beam search at ``width`` on the model's own rules.

    ``encoder_hidden_states`` None means the encoder runs on ``features``
    inside ``generate``; otherwise the encoder output is handed to the call
    (``encoder_outputs=``) and the encoder does not run again. The call is
    ``generate(num_beams=<width>, language="en", task="transcribe",
    return_timestamps=False, output_scores=True, return_dict_in_generate=True)``
    at the model's fp32; every other effective parameter stands at the
    reference's own merge of the call's kwargs over the checkpoint's
    generation config. Returns the top beam's post-prefix ids (a terminating
    end token included), its normalized ``sequences_scores`` entry and the
    five effective parameters read back from the generation the run used.
    """
    from transformers.modeling_outputs import BaseModelOutput

    kwargs = dict(
        num_beams=width,
        language="en",
        task="transcribe",
        return_timestamps=False,
        output_scores=True,
        return_dict_in_generate=True,
    )
    if encoder_hidden_states is not None:
        kwargs["encoder_outputs"] = BaseModelOutput(last_hidden_state=encoder_hidden_states)

    captured: dict = {}
    original = model._set_max_new_tokens_and_length

    def record_generation_config(**setter_kwargs):
        result = original(**setter_kwargs)
        captured["generation_config"] = setter_kwargs["generation_config"]
        return result

    model._set_max_new_tokens_and_length = record_generation_config
    try:
        output = model.generate(features, **kwargs)
    finally:
        model._set_max_new_tokens_and_length = original
    if "generation_config" not in captured:
        raise SystemExit(
            "the reference generate did not run its length setter; "
            "the effective parameters cannot be read back"
        )
    config = captured["generation_config"]
    parameters = {
        "num_beams": int(config.num_beams),
        "length_penalty": float(config.length_penalty),
        "early_stopping": bool(config.early_stopping),
        "do_sample": bool(config.do_sample),
        "max_length": int(config.max_length),
    }
    if parameters["num_beams"] != width:
        raise SystemExit(
            f"the generation used num_beams={parameters['num_beams']}, expected {width}"
        )

    sequences = output.sequences[0].tolist()
    if sequences[: len(DECODER_PREFIX)] != DECODER_PREFIX:
        raise SystemExit(
            f"beam reference prefix differ: {sequences[: len(DECODER_PREFIX)]} != {DECODER_PREFIX}"
        )
    ids = sequences[len(DECODER_PREFIX):]
    score = float(output.sequences_scores[0])
    return ids, score, parameters


def beam_stop_reason(ids: list[int], parameters: dict) -> str:
    """The top beam's stop reason: its last id is the end token, or the
    generated length plus the prefix reached ``max_length``; anything else
    is a finding."""
    if ids and ids[-1] == DECODER_EOS:
        return "eos"
    if len(ids) + len(DECODER_PREFIX) == parameters["max_length"]:
        return "max_length"
    raise SystemExit(
        f"beam reference stopped for an unknown reason: {len(ids)} generated ids, "
        f"last id {ids[-1] if ids else None}, max_length {parameters['max_length']}"
    )


def beam_references(model, features, encoder_hidden_states, out_dir: str, widths) -> tuple[dict[str, str], dict[str, dict]]:
    """The per-width beam reference arrays and the beam section's entries.

    The encoder output is computed once per input by the caller and handed to
    every decode at every width. ``entries`` maps the width as a string to
    the recorded parameters, the top beam's generated length and stop reason.
    """
    hashes: dict[str, str] = {}
    entries: dict[str, dict] = {}
    for width in widths:
        ids, score, parameters = run_beam_generate(model, features, encoder_hidden_states, width)
        stop_reason = beam_stop_reason(ids, parameters)
        ids_name, score_name = golden_voice.beam_file_names(width)
        hashes[ids_name] = save(out_dir, ids_name, np.asarray(ids, dtype=np.int64))
        hashes[score_name] = save(
            out_dir, score_name, np.asarray([score], dtype=np.float32)
        )
        entries[str(width)] = {
            **parameters,
            "generated_length": len(ids),
            "stop_reason": stop_reason,
        }
        print(
            f"beam width {width}: {len(ids)} generated ids, stop {stop_reason}, "
            f"normalized score {score:.6f}"
        )
    return hashes, entries


def insert_top_level(provenance: dict, key: str, value) -> dict:
    """Return ``provenance`` with ``key`` inserted at its sorted position."""
    if key in provenance:
        return provenance
    items = list(provenance.items())
    index = 0
    while index < len(items) and items[index][0] < key:
        index += 1
    items.insert(index, (key, value))
    return dict(items)


def merge_width_entries(recorded_entries: dict, fresh_entries: dict) -> bool:
    """Populate or assert one input's per-width beam entries. Returns True
    when a width's entry was newly recorded; drift stops the run."""
    changed = False
    for width, entry in fresh_entries.items():
        if width in recorded_entries:
            if recorded_entries[width] != entry:
                raise SystemExit(
                    f"regeneration changed the beam reference at width {width}: "
                    f"{entry!r} != {recorded_entries[width]!r}"
                )
        else:
            recorded_entries[width] = entry
            changed = True
    return changed


def merge_file_hashes(recorded_hashes: dict, fresh_hashes: dict, names) -> bool:
    """Populate or assert one hash table's entries for ``names``. Returns
    True when a name was newly recorded; a hash mismatch stops the run.

    A name the fresh table does not carry is skipped: the file was not
    produced by this run (the restored-times file on the run before the
    baseline image's step), so there is nothing to record or compare.
    """
    changed = False
    for name in names:
        if name not in fresh_hashes:
            continue
        if name in recorded_hashes:
            if recorded_hashes[name] != fresh_hashes[name]:
                raise SystemExit(
                    f"regeneration changed {name}: "
                    f"{fresh_hashes[name]} != {recorded_hashes[name]}"
                )
        else:
            recorded_hashes[name] = fresh_hashes[name]
            changed = True
    return changed


def merge_beam_section(provenance: dict, input_name: str, entries: dict) -> tuple[dict, bool]:
    """Populate or assert the provenance's beam section for one input.
    Returns the (possibly re-keyed) provenance and whether it changed."""
    changed = False
    if "beam" not in provenance:
        provenance = insert_top_level(provenance, "beam", {})
        changed = True
    if input_name not in provenance["beam"]:
        provenance["beam"][input_name] = {}
        changed = True
    if merge_width_entries(provenance["beam"][input_name], entries):
        changed = True
    return provenance, changed


def beam_handoff_check(checkpoint: str, out_dir: str, width: int) -> None:
    """Run one input at one width both ways and require byte-identical results.

    The mel-in arm lets ``generate`` run the encoder on the committed golden
    mel; the hand-in arm computes the encoder output once and passes it as
    ``encoder_outputs=``. A difference in the top beam's ids or its score is
    a finding: the run stops and never settles it by picking a side.
    """
    model = load_model(checkpoint, torch.float32)
    features = torch.from_numpy(
        np.load(os.path.join(out_dir, "mel_input_f16.npy"))
    ).to(torch.float32)
    with torch.no_grad():
        encoder_hidden_states = model.get_encoder()(features).last_hidden_state
    ids_in, score_in, parameters_in = run_beam_generate(model, features, None, width)
    ids_out, score_out, parameters_out = run_beam_generate(
        model, features, encoder_hidden_states, width
    )
    del model
    gc.collect()

    ids_identical = ids_in == ids_out
    score_identical = np.float32(score_in).tobytes() == np.float32(score_out).tobytes()
    parameters_identical = parameters_in == parameters_out
    print(f"hand-off check: golden mel at width {width}")
    print(f"  mel features in : {len(ids_in)} ids, score {score_in!r}")
    print(f"  encoder handed in: {len(ids_out)} ids, score {score_out!r}")
    print(f"  effective parameters: {parameters_out}")
    if not (ids_identical and score_identical and parameters_identical):
        raise SystemExit(
            "beam hand-off check failed: the mel-in and encoder-handed-in "
            "calls disagree; the difference is a finding, not settled here"
        )
    print("hand-off check passed: ids, score and parameters byte-identical")


def capture_decoder_layers(model, input_ids: torch.Tensor, encoder_hidden_states, output_dir: str, dtype_name: str) -> dict[str, str]:
    """Save the decoder embedding output and each decoder block's output."""
    dtype_dir = Path(output_dir) / dtype_name
    dtype_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}

    def write(name: str, tensor: torch.Tensor) -> None:
        filename = f"{name}.npy"
        hashes[filename] = save(str(dtype_dir), filename, tensor.detach().cpu().numpy())

    layers = model.model.decoder.layers
    handles = [
        layers[0].register_forward_pre_hook(
            lambda _module, args: write("decoder_hidden_00", args[0])
        )
    ]
    handles.extend(
        layer.register_forward_hook(
            lambda _module, _args, output, index=index: write(
                f"decoder_hidden_{index + 1:02d}", output[0]
            )
        )
        for index, layer in enumerate(layers)
    )
    try:
        with torch.no_grad():
            model.model.decoder(
                input_ids=input_ids, encoder_hidden_states=encoder_hidden_states, use_cache=False
            )
    finally:
        for handle in handles:
            handle.remove()
    return hashes


def decoder_golden(checkpoint: str, out_dir: str, layers_dir: str | None, widths) -> tuple[dict[str, str], dict, dict[str, dict[str, str]], dict[str, str], dict[str, dict]]:
    """Produce the decoder golden tensors and the recorded decoder facts."""
    encoder_fp32 = np.load(os.path.join(out_dir, "encoder_out_fp32.npy"))
    encoder_f16 = np.load(os.path.join(out_dir, "encoder_out_f16.npy"))
    layer_hashes: dict[str, dict[str, str]] = {}

    model_fp32 = load_model(checkpoint, torch.float32)
    enc_fp32 = torch.from_numpy(encoder_fp32).to(torch.float32)
    generated_fp32 = greedy_decode(model_fp32, enc_fp32)

    # The prefix is the reference's own; assert it against generate's returned sequence,
    # which includes the decoder input ids (return_dict_in_generate=True).
    features = torch.from_numpy(
        np.load(os.path.join(out_dir, "mel_input_f16.npy"))
    ).to(torch.float32)
    checked = model_fp32.generate(
        features,
        language="en",
        task="transcribe",
        return_timestamps=False,
        do_sample=False,
        max_new_tokens=DECODER_CHECK_TOKENS,
        return_dict_in_generate=True,
    ).sequences[0].tolist()
    if checked[: len(DECODER_PREFIX)] != DECODER_PREFIX:
        raise SystemExit(
            f"reference prefix differ: {checked[: len(DECODER_PREFIX)]} != {DECODER_PREFIX}"
        )
    generated_check = checked[len(DECODER_PREFIX):]
    matches = generated_check == generated_fp32[: len(generated_check)]

    # The beam reference at each width: the committed encoder output (computed
    # once, above the decoder stage) handed to every decode.
    beam_hashes, beam_entries = beam_references(model_fp32, features, enc_fp32, out_dir, widths)

    input_ids = DECODER_PREFIX + generated_fp32[:DECODER_TARGET_TOKENS]
    input_ids_tensor = torch.tensor([input_ids], dtype=torch.long)
    with torch.no_grad():
        hidden_fp32 = model_fp32.model.decoder(
            input_ids=input_ids_tensor, encoder_hidden_states=enc_fp32, use_cache=False
        ).last_hidden_state
        logits_fp32 = model_fp32.proj_out(hidden_fp32).float().numpy()
    if layers_dir:
        layer_hashes["fp32"] = capture_decoder_layers(
            model_fp32, input_ids_tensor, enc_fp32, layers_dir, "fp32"
        )
    del model_fp32
    gc.collect()

    model_f16 = load_model(checkpoint, torch.float16)
    enc_f16 = torch.from_numpy(encoder_f16).to(torch.float16)
    generated_f16 = greedy_decode(model_f16, enc_f16)
    with torch.no_grad():
        hidden_f16 = model_f16.model.decoder(
            input_ids=input_ids_tensor, encoder_hidden_states=enc_f16, use_cache=False
        ).last_hidden_state
        logits_f16 = model_f16.proj_out(hidden_f16).float().numpy()
    if layers_dir:
        layer_hashes["f16"] = capture_decoder_layers(
            model_f16, input_ids_tensor, enc_f16, layers_dir, "f16"
        )
    suppress, begin_suppress = suppression_lists(model_f16)
    del model_f16
    gc.collect()

    hashes = {
        "decoder_input_ids.npy": save(
            out_dir, "decoder_input_ids.npy", np.asarray([input_ids], dtype=np.int64)
        ),
        "decoder_logits_fp32.npy": save(
            out_dir, "decoder_logits_fp32.npy", logits_fp32.astype(np.float32)
        ),
        "decoder_logits_f16.npy": save(
            out_dir, "decoder_logits_f16.npy", logits_f16.astype(np.float16)
        ),
        "decoder_greedy_fp32.npy": save(
            out_dir, "decoder_greedy_fp32.npy", np.asarray(generated_fp32, dtype=np.int64)
        ),
        "decoder_greedy_f16.npy": save(
            out_dir, "decoder_greedy_f16.npy", np.asarray(generated_f16, dtype=np.int64)
        ),
    }
    meta = {
        "forced_prefix": DECODER_PREFIX,
        "target_tokens": DECODER_TARGET_TOKENS,
        "suppress_tokens": suppress,
        "begin_suppress_tokens": begin_suppress,
        "greedy_fp32_len": len(generated_fp32) + len(DECODER_PREFIX),
        "greedy_f16_len": len(generated_f16) + len(DECODER_PREFIX),
        "generate_matches_manual_prefix": bool(matches),
        "f16_matches_fp32": bool(generated_f16 == generated_fp32),
    }
    return hashes, meta, layer_hashes, beam_hashes, beam_entries


def window_reference_paths(name: str) -> dict[str, str]:
    """The windowing crate's committed records one fixture's windows read.

    The per-window references are cut from the speech-windowing goldens'
    committed input — the samples that crate's own generator wrote as its
    installed library decoded the fixture audio — and follow the chunk list and
    window records that crate committed for the same input.
    """
    windowing = os.path.join(os.path.dirname(CRATE_ROOT), "colcheia-speech-windowing", "golden")
    input_name = golden_voice.WINDOWING_INPUTS[name]["input"]
    return {
        "chunks": os.path.join(windowing, "chunks", input_name + ".txt"),
        "windows": os.path.join(
            windowing,
            "windows",
            f"{input_name}__max{golden_voice.WINDOW_MAX_SECONDS}.txt",
        ),
        "input": os.path.join(windowing, "inputs", input_name + ".f32"),
    }


def repository_path(path: str) -> str:
    """A path recorded in a committed record: repository-relative, POSIX."""
    root = os.path.dirname(os.path.dirname(CRATE_ROOT))
    return os.path.relpath(path, root).replace(os.sep, "/")


def timestamped_decode(model, features, encoder_hidden_states, tokenizer):
    """The reference's timestamped greedy decode, read whole from its own call.

    The call is the item's and nothing else that changes the decode is passed.
    The returned sequence is the raw generate output, its three-token prompt
    first; the post-prefix ids are what follows it, the end token included when
    the decode emitted one. The paired segments are the reference's own
    (``_retrieve_segment``), each with its start, end, tokens and the text the
    committed tokenizer builds from them.
    """
    from transformers.modeling_outputs import BaseModelOutput

    prefix = golden_voice.TIMESTAMPED_PROMPT
    max_positions = int(model.generation_config.max_length)
    if max_positions != golden_voice.TIMESTAMPED_MAX_POSITIONS:
        raise SystemExit(
            f"the generation record's max_length is {max_positions}, not the "
            f"recorded {golden_voice.TIMESTAMPED_MAX_POSITIONS}"
        )
    kwargs = dict(
        return_timestamps=True,
        language="en",
        task="transcribe",
        do_sample=False,
        num_beams=1,
        return_dict_in_generate=True,
    )
    if encoder_hidden_states is not None:
        kwargs["encoder_outputs"] = BaseModelOutput(
            last_hidden_state=encoder_hidden_states
        )
    output = model.generate(features, **kwargs)
    paired = output["segments"][0]
    if not paired:
        raise SystemExit("the timestamped reference returned no paired segments")
    raw = [int(token) for token in paired[0]["result"]["sequences"].tolist()]
    if raw[: len(prefix)] != prefix:
        raise SystemExit(
            f"timestamped reference prefix differ: {raw[: len(prefix)]} != {prefix}"
        )
    ids = raw[len(prefix):]
    segments = []
    for segment in paired:
        tokens = [int(token) for token in segment["tokens"]]
        segments.append(
            {
                "start": float(segment["start"]),
                "end": float(segment["end"]),
                "text": tokenizer.decode(tokens, skip_special_tokens=True),
                "tokens": tokens,
            }
        )
    return ids, segments, max_positions


def timestamped_stop_reason(ids: list[int], max_positions: int) -> str:
    """``eos``, ``max_length`` or ``other``, the names the decode reads use."""
    if ids and ids[-1] == DECODER_EOS:
        return "eos"
    if len(ids) + len(golden_voice.TIMESTAMPED_PROMPT) == max_positions:
        return "max_length"
    return "other"


def timestamped_reference(model, features, encoder_hidden_states, tokenizer, fixture_dir: str, name: str) -> dict:
    """The whole-fixture timestamped reference and its committed files."""
    ids, segments, max_positions = timestamped_decode(
        model, features, encoder_hidden_states, tokenizer
    )
    record = {
        "fixture": name,
        "prompt": golden_voice.TIMESTAMPED_PROMPT,
        "max_positions": max_positions,
        "generated_length": len(ids),
        "stop_reason": timestamped_stop_reason(ids, max_positions),
        "segments": segments,
    }
    save(fixture_dir, golden_voice.TIMESTAMPED_IDS_FILE, np.asarray(ids, dtype=np.int64))
    write_json(os.path.join(fixture_dir, golden_voice.TIMESTAMPED_SEGMENTS_FILE), record)
    print(
        f"timestamped reference on the whole fixture: {len(ids)} generated ids, "
        f"stop {record['stop_reason']}, {len(segments)} segments"
    )
    return record


def write_json(path: str, payload) -> str:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    return sha256_file(path)


def read_windowing_input(name: str):
    """The windowing crate's committed input for one fixture, asserted.

    Returns the input's path, its sha256 and its samples as a little-endian
    f32 array; the sha256 and the sample count are asserted against the
    recorded entry before anything is cut.
    """
    import numpy as np

    paths = window_reference_paths(name)
    expected = golden_voice.WINDOWING_INPUTS[name]
    for path in (paths["chunks"], paths["windows"], paths["input"]):
        if not os.path.isfile(path):
            raise SystemExit(f"the windowing record {os.path.basename(path)} is missing")
    input_sha256 = sha256_file(paths["input"])
    if input_sha256 != expected["sha256"]:
        raise SystemExit(
            f"the windowing input for {expected['input']} is {input_sha256}, "
            f"not the recorded {expected['sha256']}"
        )
    samples = np.fromfile(paths["input"], dtype="<f4")
    if len(samples) != expected["samples"]:
        raise SystemExit(
            f"the windowing input for {expected['input']} holds {len(samples)} "
            f"samples, expected {expected['samples']}"
        )
    return paths, input_sha256, samples


def window_references(model, extractor, tokenizer, name: str, fixture_dir: str) -> dict:
    """The per-window timestamped references: the collector's cut, decoded.

    Each window's audio is ``audio[start:end]`` over its chunks in order, the
    collector's own cut, taken from the windowing crate's committed input; the
    reference's feature extractor pads that cut to the sample window exactly as
    it pads a whole fixture. The record carries, per window in order, the cut's
    chunk bounds, its sample count, the post-prefix ids, the stop reason and
    the paired segments with window-relative times.
    """
    import numpy as np

    paths, input_sha256, samples = read_windowing_input(name)
    expected = golden_voice.WINDOWING_INPUTS[name]
    chunks = golden_voice.read_chunk_list(paths["chunks"])
    windows = golden_voice.read_window_records(paths["windows"])
    if not windows:
        raise SystemExit(
            f"the windowing goldens record no window for {expected['input']}: "
            "a fixture with no window has no per-window reference"
        )

    entries = []
    for index, window in enumerate(windows):
        pieces = [samples[start:end] for start, end in window["segments"]]
        cut = np.concatenate(pieces) if pieces else np.zeros(0, dtype="<f4")
        if len(cut) != window["audio_length_samples"]:
            raise SystemExit(
                f"window {index} of {expected['input']}: the listed segments cut "
                f"{len(cut)} samples, the window carries "
                f"{window['audio_length_samples']}; the listing is not the cut"
            )
        if len(cut) == 0:
            raise SystemExit(
                f"window {index} of {expected['input']} carries no samples: "
                "a zero-sample window has no reference decode"
            )
        features = extractor(
            cut, sampling_rate=16000, padding="max_length", return_tensors="np"
        )["input_features"]
        ids, segments, max_positions = timestamped_decode(
            model, torch.from_numpy(features).to(torch.float32), None, tokenizer
        )
        entries.append(
            {
                "index": index,
                "chunks": [[int(start), int(end)] for start, end in window["segments"]],
                "audio_length_samples": int(len(cut)),
                "generated_length": len(ids),
                "stop_reason": timestamped_stop_reason(ids, max_positions),
                "ids": ids,
                "segments": segments,
            }
        )
        print(
            f"window {index} of {expected['input']}: {len(cut)} samples, "
            f"{len(ids)} generated ids, stop {entries[-1]['stop_reason']}, "
            f"{len(segments)} segments"
        )

    record = {
        "fixture": name,
        "window_max_seconds": golden_voice.WINDOW_MAX_SECONDS,
        "prompt": golden_voice.TIMESTAMPED_PROMPT,
        "max_positions": max_positions,
        "chunk_list": {
            "path": repository_path(paths["chunks"]),
            "sha256": sha256_file(paths["chunks"]),
            "chunks": [[int(start), int(end)] for start, end in chunks],
        },
        "input": {
            "path": repository_path(paths["input"]),
            "sha256": input_sha256,
            "samples": int(len(samples)),
        },
        "windows": entries,
    }
    write_json(os.path.join(fixture_dir, golden_voice.TIMESTAMPED_WINDOWS_FILE), record)
    return record


def frontend_arrays(extractor, samples, fixture_dir: str, expected_sha256: str) -> None:
    """The window set's waveform and the two frontend log-mel arrays.

    The waveform is the windowing crate's committed input as a ``(1, N)``
    little-endian f32 array; its data bytes are asserted equal to that input's
    bytes before the arrays are computed. The log-mel arrays are the root set's
    two paths — the extractor at fp32, then the same extractor's pipeline
    evaluated in float64 — on the waveform padded to the record's sample
    window.
    """
    import numpy as np

    waveform = np.ascontiguousarray(samples, dtype="<f4").reshape(1, -1)
    digest = hashlib.sha256(waveform.tobytes()).hexdigest()
    if digest != expected_sha256:
        raise SystemExit(
            f"the waveform's data bytes are {digest}, not the windowing input's "
            f"{expected_sha256}"
        )
    save(fixture_dir, golden_voice.WAVEFORM_FILE, waveform)
    features_fp32 = extractor(
        waveform[0], sampling_rate=16000, return_tensors="np"
    )["input_features"]
    if features_fp32.shape != (1, N_MELS, N_FRAMES):
        raise SystemExit(
            f"the window set's frontend mel is {features_fp32.shape}, "
            f"expected (1, {N_MELS}, {N_FRAMES})"
        )
    save(fixture_dir, golden_voice.FRONTEND_FP32_FILE, features_fp32)
    features_fp64 = extract_logmel_fp64(extractor, waveform[0])
    save(fixture_dir, golden_voice.FRONTEND_FP64_FILE, features_fp64)
    print(
        "window set frontend arrays: waveform "
        f"{waveform.shape} sha256 {digest}, frontend "
        f"{features_fp32.shape}, padding region constant "
        f"{float(features_fp32[0, :, -1].max()):.16g}"
    )


def voice_golden(checkpoint: str, out_dir: str, name: str, widths) -> None:
    """Regenerate one voice fixture under ``golden/voice/<name>/``.

    The committed audio and transcript are the inputs; every array is derived
    from them. The acceptance rule runs on the fp32 decode's text, and the
    provenance ``voice`` entry is populated on the first run and asserted
    field by field on every later run.
    """
    import soundfile as sf
    import torchaudio
    from transformers import AutoTokenizer

    if name not in golden_voice.FIXTURES:
        raise SystemExit(
            f"unknown voice fixture {name!r}: {sorted(golden_voice.FIXTURES)}"
        )
    spec = golden_voice.FIXTURES[name]
    fixture_dir = os.path.join(out_dir, "voice", name)
    audio_path = os.path.join(fixture_dir, spec["audio_file"])
    transcript_path = os.path.join(fixture_dir, golden_voice.TRANSCRIPT_FILE)
    for path in (audio_path, transcript_path):
        if not os.path.isfile(path):
            raise SystemExit(f"the committed input {path} is missing")

    torch.use_deterministic_algorithms(True)

    # 1. The waveform. The human clip is already 16 kHz; the synthesized
    #    audio is 24 kHz and is resampled with torchaudio (the method and
    #    version are recorded in the entry).
    waveform, rate = sf.read(audio_path, dtype="float32")
    if waveform.ndim != 1:
        raise SystemExit(f"{spec['audio_file']} is not mono")
    if rate != spec["sample_rate_hz"]:
        raise SystemExit(
            f"{spec['audio_file']} is {rate} Hz, expected {spec['sample_rate_hz']}"
        )
    audio_read = "soundfile"
    if spec["kind"] == "synthesized":
        with open(audio_path, "rb") as handle:
            raw = handle.read()
        payload_samples = (len(raw) - 44) // 2
        sf_frames = len(waveform)
        if sf_frames != payload_samples:
            # The service streams the WAV with a placeholder for its data
            # size, so the reader's frame count disagrees with the payload:
            # the payload after the 44-byte header is read by hand.
            pcm = np.frombuffer(raw[44:], dtype="<i2")
            waveform = pcm.astype(np.float32) / 32768.0
            rate = 24000
            audio_read = (
                "the payload after the 44-byte header read by hand as int16 "
                "mono: the streamed WAV carries a placeholder data size, so "
                f"soundfile reported {sf_frames} frames against "
                f"{payload_samples} payload samples"
            )
    resample = None
    if rate == 24000:
        resampler = torchaudio.transforms.Resample(orig_freq=24000, new_freq=16000)
        waveform = resampler(torch.from_numpy(waveform)).numpy()
        resample = {
            "method": "torchaudio.transforms.Resample",
            "version": torchaudio.__version__,
        }
        rate = 16000
    if "duration_seconds" in spec:
        expected_samples = int(round(spec["duration_seconds"] * rate))
        if len(waveform) != expected_samples:
            raise SystemExit(
                f"{spec['audio_file']} is {len(waveform)} samples, "
                f"expected {expected_samples}"
            )

    # 2. The frontend mel. WhisperFeatureExtractor at the pinned transformers
    #    pads with padding="max_length" (the pinned default, stated here) to
    #    the checkpoint's n_samples = 480000 (30 s at 16 kHz -> 3000 frames);
    #    max_length stays at its None default, which falls back to n_samples.
    extractor = WhisperFeatureExtractor.from_pretrained(checkpoint)
    features = extractor(
        waveform, sampling_rate=16000, padding="max_length", return_tensors="np"
    )["input_features"]
    if features.shape != (1, N_MELS, N_FRAMES):
        raise SystemExit(
            f"the frontend mel is {features.shape}, expected (1, {N_MELS}, {N_FRAMES})"
        )
    save(fixture_dir, golden_voice.MEL_FILE, features.astype(np.float16))
    mel_loaded = torch.from_numpy(
        np.load(os.path.join(fixture_dir, golden_voice.MEL_FILE))
    )

    # 3. The fp32 and f16 encoder runs on the committed mel cast up, as the
    #    root set does, and the two greedy decodes through the same
    #    greedy_decode the root set uses, the encoder states in memory. The
    #    fp32 pass also runs the beam reference at each width and the
    #    timestamped reference on the whole fixture: the encoder output is
    #    computed once per fixture (this pass) and handed to every decode at
    #    every width, so the greedy and timestamped references share it.
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    generated = {}
    beam_entries: dict[str, dict] = {}
    timestamped_whole: dict = {}
    window_record: dict = {}
    for dtype_name, dtype in (("fp32", torch.float32), ("f16", torch.float16)):
        model = load_model(checkpoint, dtype)
        with torch.no_grad():
            cast = mel_loaded.float() if dtype == torch.float32 else mel_loaded.half()
            encoder_states = model.get_encoder()(cast).last_hidden_state
        generated[dtype_name] = greedy_decode(model, encoder_states)
        if dtype_name == "fp32":
            # The entry's hash table below covers the saved arrays; only the
            # beam section's per-width entries are needed here.
            _, beam_entries = beam_references(
                model, cast, encoder_states, fixture_dir, widths
            )
            # The whole-fixture timestamped reference: the oracle of the
            # decoder-timestamped sub-test alone, on the same encoder input
            # the greedy reference was taken on.
            timestamped_whole = timestamped_reference(
                model, cast, encoder_states, tokenizer, fixture_dir, name
            )
            # The per-window references the long-form comparison reads: the
            # collector's cut of the windowing goldens' committed input.
            window_record = window_references(
                model, extractor, tokenizer, name, fixture_dir
            )
        del model, encoder_states
        gc.collect()

    # 3b. The window set's waveform and frontend arrays, from the same
    #     committed input the per-window cut indexes. The extractor's fp64
    #     path patches it in place, so this runs after every fp32 use of it.
    paths, library_sha256, library_samples = read_windowing_input(name)
    if name == golden_voice.WINDOW_FIXTURE:
        frontend_arrays(extractor, library_samples, fixture_dir, library_sha256)
    waveforms = {
        "voice_pipeline_samples": int(len(waveform)),
        "library_samples": int(len(library_samples)),
        "bitwise_equal": bool(
            len(waveform) == len(library_samples)
            and np.array_equal(
                np.asarray(waveform, dtype="<f4").view(np.uint32),
                library_samples.astype("<f4", copy=False).view(np.uint32),
            )
        ),
        "library_sha256": library_sha256,
    }
    print(
        "waveforms: the voice pipeline's decode "
        f"{waveforms['voice_pipeline_samples']} samples, the library's "
        f"{waveforms['library_samples']}, bitwise equal "
        f"{waveforms['bitwise_equal']}"
    )

    f16_matches = generated["f16"] == generated["fp32"]
    if not f16_matches:
        raise SystemExit(
            f"the f16 decode disagrees with the fp32 decode on {name}: "
            f"{len(generated['f16'])} tokens against {len(generated['fp32'])}; "
            "the fixture is replaced or excluded by a project decision, "
            "never kept as a silent oracle"
        )

    # 4. The fp32 ids decoded to text with the checkpoint's tokenizer,
    #    special tokens skipped; that text goes to the rule. The timestamped
    #    references are the reference's own output and are not re-accepted
    #    under the no-timestamps coverage rule.
    decoded_text = tokenizer.decode(generated["fp32"], skip_special_tokens=True)
    with open(transcript_path, encoding="utf-8") as handle:
        transcript = handle.read()
    verdict = golden_voice.acceptance_verdict(transcript, decoded_text, generated["fp32"])
    if not verdict["accepted"]:
        raise SystemExit(f"fixture {name} fails acceptance: {verdict}")

    # 5. The id arrays, the inventory and the hash table. The restored-times
    #    file is the baseline image's output: on the run before that step it is
    #    absent and not yet recorded, so it is allowed to be missing here.
    save(
        fixture_dir,
        golden_voice.GREEDY_FP32_FILE,
        np.asarray(generated["fp32"], dtype=np.int64),
    )
    save(
        fixture_dir,
        golden_voice.GREEDY_F16_FILE,
        np.asarray(generated["f16"], dtype=np.int64),
    )
    provenance_path = os.path.join(out_dir, "PROVENANCE.json")
    with open(provenance_path, encoding="utf-8") as handle:
        provenance = json.load(handle)
    voice = provenance.setdefault("voice", {})
    restored_name = golden_voice.TIMESTAMPED_RESTORED_FILE
    recorded_hashes = voice[name]["sha256"] if name in voice else {}
    allow_missing = () if restored_name in recorded_hashes else (restored_name,)
    golden_voice.check_inventory(fixture_dir, name, allow_missing=allow_missing)
    sha256 = golden_voice.sha256_table(fixture_dir, name, allow_missing=allow_missing)
    devices = {filename: "cpu" for filename in sha256}

    timestamped_section = {
        "prompt": golden_voice.TIMESTAMPED_PROMPT,
        "max_positions": timestamped_whole["max_positions"],
        "generated_length": timestamped_whole["generated_length"],
        "stop_reason": timestamped_whole["stop_reason"],
        "ids_file": golden_voice.TIMESTAMPED_IDS_FILE,
        "segments_file": golden_voice.TIMESTAMPED_SEGMENTS_FILE,
        "windows": {
            "max_seconds": golden_voice.WINDOW_MAX_SECONDS,
            "count": len(window_record["windows"]),
            "chunk_list": {
                "path": window_record["chunk_list"]["path"],
                "sha256": window_record["chunk_list"]["sha256"],
            },
            "input": {
                "path": window_record["input"]["path"],
                "sha256": window_record["input"]["sha256"],
                "samples": window_record["input"]["samples"],
            },
            "entries": [
                {
                    "index": window["index"],
                    "chunks": window["chunks"],
                    "audio_length_samples": window["audio_length_samples"],
                    "generated_length": window["generated_length"],
                    "stop_reason": window["stop_reason"],
                }
                for window in window_record["windows"]
            ],
        },
        "restored_file": restored_name,
        "images": {
            "reference": {
                "digest": IMAGE_DIGEST,
                "transformers": transformers.__version__,
                "torch": torch.__version__,
                "numpy": np.__version__,
            },
            "baseline": {
                "digest": golden_voice.BASELINE_IMAGE_DIGEST,
                **golden_voice.BASELINE_LIBRARY,
                "sources": dict(golden_voice.BASELINE_SOURCES),
            },
        },
    }

    # 6. The provenance voice entry: populated on the first run, asserted
    #    against the recorded entry on every later run.
    entry = golden_voice.fixture_entry(
        name,
        sha256=sha256,
        devices=devices,
        greedy_fp32_len=len(generated["fp32"]),
        greedy_f16_len=len(generated["f16"]),
        f16_matches_fp32=f16_matches,
        fp32_eos=golden_voice.fp32_ends_with_eos(generated["fp32"]),
        acceptance=verdict,
        resample=resample,
        audio_read=audio_read,
        audio_bytes=os.path.getsize(audio_path),
        timestamped=timestamped_section,
        waveforms=waveforms,
    )
    beam_names = [fname for width in widths for fname in golden_voice.beam_file_names(width)]
    new_names = list(golden_voice.TIMESTAMPED_FILES)
    if name == golden_voice.WINDOW_FIXTURE:
        new_names += [
            golden_voice.WAVEFORM_FILE,
            golden_voice.FRONTEND_FP32_FILE,
            golden_voice.FRONTEND_FP64_FILE,
        ]
    if name in voice:
        recorded_entry = voice[name]
        # The beam reference's arrays and figures, and the timestamped
        # section, are asserted once recorded and populated on the first run
        # that produces them.
        changed = merge_file_hashes(recorded_entry["sha256"], entry["sha256"], beam_names + new_names)
        for filename in beam_names + new_names:
            if filename not in entry["devices"]:
                continue
            if filename not in recorded_entry["devices"]:
                recorded_entry["devices"][filename] = "cpu"
                changed = True
        if golden_voice.merge_recorded_fields(recorded_entry, entry):
            changed = True
        provenance, section_changed = merge_beam_section(provenance, name, beam_entries)
        changed = changed or section_changed
        if changed:
            golden_voice.write_provenance(provenance_path, provenance)
            print(f"recorded the beam and timestamped references for {name}")
        golden_voice.assert_no_drift(recorded_entry, entry)
        print(f"regeneration reproduced every recorded hash and figure for {name}")
    else:
        voice[name] = entry
        provenance, _ = merge_beam_section(provenance, name, beam_entries)
        golden_voice.write_provenance(provenance_path, provenance)
        print(f"populated the voice entry for {name}")
    print(json.dumps(entry["acceptance"], indent=2, sort_keys=True))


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
    parser.add_argument(
        "--voice",
        metavar="FIXTURE",
        help="regenerate one voice fixture under golden/voice/FIXTURE "
        "(the committed audio and transcript are the inputs)",
    )
    parser.add_argument(
        "--width",
        type=int,
        nargs="+",
        metavar="N",
        default=None,
        help="beam reference widths (default: the committed widths 5 and 2)",
    )
    parser.add_argument(
        "--beam-handoff-check",
        action="store_true",
        help="run the beam hand-off check on the golden mel and exit",
    )
    args = parser.parse_args()
    if not args.checkpoint:
        raise SystemExit("set WHISPER_CHECKPOINT to the checkpoint directory")
    if args.width:
        widths = tuple(dict.fromkeys(args.width))
    else:
        widths = golden_voice.BEAM_COMMITTED_WIDTHS
    for width in widths:
        if width < 1:
            raise SystemExit(f"the beam width must be a positive integer, got {width}")
    if args.beam_handoff_check:
        if args.voice or args.layers:
            raise SystemExit("--beam-handoff-check runs the golden mel only; no --voice or --layers")
        beam_handoff_check(args.checkpoint, args.out, widths[0])
        return
    if args.voice:
        if args.layers:
            raise SystemExit(
                "--layers is the root set's; the voice path writes no per-layer arrays"
            )
        voice_golden(args.checkpoint, args.out, args.voice, widths)
        return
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

    # 7. The decoder goldens: the forced token sequence, the teacher-forced logits and
    # the reference greedy output, and the beam reference at each width.
    decoder_hashes, decoder_meta, decoder_layer_hashes, beam_hashes, beam_entries = decoder_golden(
        args.checkpoint, args.out, args.layers, widths
    )
    hashes.update(decoder_hashes)
    hashes.update(beam_hashes)
    for kind, tensors in decoder_layer_hashes.items():
        layer_hashes.setdefault(kind, {}).update(tensors)

    beam_names = [fname for width in widths for fname in golden_voice.beam_file_names(width)]
    provenance = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "image_digest": IMAGE_DIGEST,
        "model_revision": MODEL_REVISION,
        "config_sha256": sha256_file(os.path.join(args.checkpoint, "config.json")),
        "seeds": {"mel": MEL_SEED, "waveform": WAVEFORM_SEED},
        "devices": {name: "cpu" for name in (*TENSORS, *beam_names)},
        "decoder": decoder_meta,
        "sha256": hashes,
        "beam": {BEAM_ROOT_INPUT: beam_entries},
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
        for key in (
            "torch",
            "transformers",
            "numpy",
            "image_digest",
            "model_revision",
            "decoder",
        ):
            if recorded.get(key) != provenance[key]:
                raise SystemExit(
                    f"regeneration changed {key}: {provenance[key]!r} != {recorded.get(key)!r}"
                )
        for name in TENSORS:
            if recorded["sha256"].get(name) != hashes[name]:
                raise SystemExit(
                    f"regeneration changed {name}: {hashes[name]} != {recorded['sha256'].get(name)}"
                )
        # The beam reference: asserted once recorded, populated on the first
        # run that produces it — the hash table, the devices and the beam
        # section alike. Only this input's own entries are touched, so the
        # voice entries the voice commands recorded stand as they are.
        changed = merge_file_hashes(recorded["sha256"], hashes, beam_names)
        for name in beam_names:
            if name not in recorded["devices"]:
                recorded["devices"][name] = "cpu"
                changed = True
        recorded, section_changed = merge_beam_section(recorded, BEAM_ROOT_INPUT, beam_entries)
        changed = changed or section_changed
        if "config_sha256" in recorded:
            if recorded["config_sha256"] != provenance["config_sha256"]:
                raise SystemExit(
                    "regeneration changed config_sha256: "
                    f"{provenance['config_sha256']} != {recorded['config_sha256']}"
                )
        else:
            # The field was added after the fixture was first committed; the
            # regeneration populates it here and asserts it on every later run.
            recorded["config_sha256"] = provenance["config_sha256"]
            changed = True
        if changed:
            golden_voice.write_provenance(provenance_path, recorded)
            print("regeneration recorded the beam reference and any new fields")
        else:
            print("regeneration reproduced every recorded sha256")
    else:
        golden_voice.write_provenance(provenance_path, provenance)

    for name in TENSORS:
        print(f"{name} {hashes[name]}")


if __name__ == "__main__":
    main()
