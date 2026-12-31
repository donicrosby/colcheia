#!/usr/bin/env python3
"""Capture the talker's reference logits from the pinned Qwen3-TTS reference.

The CustomVoice 0.6B engine's talker decoder is checked against the
`qwen-tts` reference: for a fixed text, speaker and language the reference
decodes greedily, and the talker's per-step codebook-0 logits over that code
prefix are the reference the engine's teacher-forced logits are compared to.

The script loads the checkpoint at the pinned revision and drives the
reference's greedy decode (no sampling, so every input codec token is the
previous step's argmax — the teacher-forced path). It records, for a short
fixed number of steps:

* the talker's input embedding sequence for the prompt prefill, and one row
  per decode step — the exact tensors the reference fed its decoder stack;
* the raw codebook-0 logits at each step (the codec head's output, before
  any suppression processor), in fp32;
* the reference's codec tokens and the tokenized prompt.

Run it inside a CPU-only container on a developer's own system; the
fixture's README carries the container image and the exact command. The
model is fetched at a pinned revision, so the outputs carry no machine
state. It writes `<out>/talker.safetensors` and `<out>/provenance.json` and
prints the fixture's sha256 on stdout.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import pathlib

import numpy as np
import torch
from safetensors.numpy import save_file

# The pinned reference: `qwen-tts` 0.1.1 on PyPI and the model revision the
# speech-synthesis change names for the CustomVoice 0.6B family.
MODEL_REPO = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
MODEL_REVISION = "85e237c12c027371202489a0ec509ded67b5e4b5"

# The CPU-only container the fixture is captured in. It is a bare Python
# image; the reproduction recipe installs the CPU wheels and the reference
# package into it (the fixture's README carries the command).
IMAGE_DIGEST = "sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76"

# The fixed utterance the fixture is captured from.
DEFAULT_TEXT = "Hello, this is a fixed reference utterance."
DEFAULT_SPEAKER = "ryan"
DEFAULT_LANGUAGE = "English"
DEFAULT_STEPS = 6


def parse_args() -> argparse.Namespace:
    here = pathlib.Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=here.parent / "tests/fixtures/custom-voice-0.6b/talker",
        help="the directory the fixture is written to",
    )
    parser.add_argument("--model-dir", default=None, help="a local checkpoint directory")
    parser.add_argument("--repo", default=MODEL_REPO, help="the model repository")
    parser.add_argument("--revision", default=MODEL_REVISION, help="the model revision")
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument("--speaker", default=DEFAULT_SPEAKER)
    parser.add_argument("--language", default=DEFAULT_LANGUAGE)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument(
        "--image-digest",
        default=IMAGE_DIGEST,
        help="the container image the reference ran in, recorded in the provenance",
    )
    return parser.parse_args()


def load_reference(args: argparse.Namespace):
    """Load the pinned reference at the given revision on the CPU."""
    from qwen_tts import Qwen3TTSModel

    model_dir = args.model_dir
    if model_dir is None:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(args.repo, revision=args.revision)
    return Qwen3TTSModel.from_pretrained(model_dir, device_map="cpu", dtype=torch.float32)


def run_reference(model, text: str, speaker: str, language: str, steps: int):
    """Run the reference's greedy decode and capture the decoder's inputs.

    The inner decoder stack consumes one `inputs_embeds` tensor per call:
    the prompt prefill first, then one row per decode step. The talker's
    `forward` returns the codec head's logits over the same sequence, so
    capturing both records exactly what the reference fed and produced.
    """
    from qwen_tts.core.models import modeling_qwen3_tts as M

    captured = {"embeds": [], "logits": [], "codes": None}

    decoder = M.Qwen3TTSTalkerModel
    original_decoder_forward = decoder.forward

    @functools.wraps(original_decoder_forward)
    def decoder_forward(self, *args, **kwargs):
        embeds = kwargs.get("inputs_embeds")
        if embeds is not None:
            captured["embeds"].append(embeds.detach().float().cpu().numpy())
        return original_decoder_forward(self, *args, **kwargs)

    decoder.forward = decoder_forward

    talker = M.Qwen3TTSTalkerForConditionalGeneration
    original_talker_forward = talker.forward

    @functools.wraps(original_talker_forward)
    def talker_forward(self, *args, **kwargs):
        out = original_talker_forward(self, *args, **kwargs)
        captured["logits"].append(out.logits.detach().float().cpu().numpy())
        return out

    talker.forward = talker_forward

    top = M.Qwen3TTSForConditionalGeneration
    original_generate = top.generate

    @functools.wraps(original_generate)
    def generate(self, *args, **kwargs):
        result = original_generate(self, *args, **kwargs)
        captured["codes"] = result[0]
        return result

    top.generate = generate

    prompt_text = model._build_assistant_text(text)
    prompt_ids = model._tokenize_texts([prompt_text])[0].numpy().astype(np.int64).reshape(-1)

    model.generate_custom_voice(
        text=[text],
        speaker=[speaker],
        language=[language],
        non_streaming_mode=True,
        do_sample=False,
        subtalker_dosample=False,
        max_new_tokens=steps,
    )
    frames = captured["codes"][0].numpy().astype(np.int64)  # [decoded frames, 16]
    return prompt_text, prompt_ids, captured, frames


def collect(captured, steps: int):
    """Assemble the recorded tensors.

    The first decoder call is the prompt prefill: its input is the composed
    dual-track embedding sequence and its logits are the full-context logits
    over that sequence. Every later call is one decode step: its input is a
    single row and its logits predict the next codebook-0 token.
    """
    embeds = captured["embeds"]
    logits = captured["logits"]
    if len(logits) != steps:
        raise SystemExit(f"expected {steps} generation steps, captured {len(logits)}")

    prefill_inputs = embeds[0][0]  # [T, H]
    prefill_logits = logits[0][0]  # [T, V]
    step_inputs = np.stack([embeds[i][0, 0] for i in range(1, len(embeds))])  # [S, H]
    if step_inputs.shape[0] != steps - 1:
        raise SystemExit(f"expected {steps - 1} decode steps, captured {step_inputs.shape[0]}")

    per_step_logits = np.stack(
        [prefill_logits[-1]] + [logits[i][0, -1] for i in range(1, len(logits))]
    )  # [steps, V]
    return prefill_inputs, step_inputs, per_step_logits


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0)

    model = load_reference(args)
    prompt_text, prompt_ids, captured, frames = run_reference(
        model, args.text, args.speaker, args.language, args.steps
    )
    prefill_inputs, step_inputs, logits = collect(captured, args.steps)

    # Greedy decoding means each step's codebook-0 token is the logits'
    # argmax. The reference's own decoded frames are the codebook-0 column of
    # its returned codes; every step but the last was fed back as the next
    # input, so the first len(frames) tokens must match it.
    codec_ids = logits.argmax(axis=-1).astype(np.int64)
    if not np.array_equal(codec_ids[: len(frames)], frames[:, 0]):
        raise SystemExit(
            "the logits' argmax does not match the reference's decoded frames: "
            f"{codec_ids.tolist()} != {frames[:, 0].tolist()}"
        )

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    fixture = out / "talker.safetensors"
    save_file(
        {
            "prefill_inputs": prefill_inputs.astype(np.float32),
            "step_inputs": step_inputs.astype(np.float32),
            "logits": logits.astype(np.float32),
            "codec_ids": codec_ids.astype(np.int32),
            "prompt_ids": prompt_ids.astype(np.int32),
        },
        str(fixture),
    )
    provenance = {
        "image_digest": args.image_digest,
        "model_repo": args.repo,
        "model_revision": args.revision,
        "text": args.text,
        "speaker": args.speaker,
        "language": args.language,
        "non_streaming_mode": True,
        "do_sample": False,
        "subtalker_dosample": False,
        "steps": args.steps,
        "prompt_text": prompt_text,
        "prompt_ids": prompt_ids.tolist(),
        "codec_ids": codec_ids.tolist(),
        "reference_frames": frames.tolist(),
        "shapes": {
            "prefill_inputs": list(prefill_inputs.shape),
            "step_inputs": list(step_inputs.shape),
            "logits": list(logits.shape),
        },
    }
    (out / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2) + "\n")

    digest = hashlib.sha256(fixture.read_bytes()).hexdigest()
    prov = hashlib.sha256((out / "PROVENANCE.json").read_bytes()).hexdigest()
    print("talker.safetensors sha256:", digest)
    print("PROVENANCE.json sha256:", prov)
    print("shapes:", provenance["shapes"])
    print("codec_ids:", codec_ids.tolist())


if __name__ == "__main__":
    main()
