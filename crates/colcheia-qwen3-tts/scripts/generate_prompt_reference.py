#!/usr/bin/env python3
"""Capture the reference talker's prompt compositions for the committed texts.

For every text of the committed tokenizer reference this script drives the
pinned reference's own prompt builder through `Qwen3TTSModel.generate_custom_voice`
in both language conditions (a named language: the prefill naming the language;
`auto`: the prefill naming the codec's nothink id) and both track layouts
(streaming and non-streaming). The builder's embedding calls and the composed
tensors it hands the talker are recorded through forward hooks and a stubbed
talker generate call, so the token ids and the embeddings written to the
fixture are the reference's own.

The script checks that the ids it assembles reproduce the captured embeddings
before it writes the fixture.

Run it in the pinned CPU container described in the fixture README.
"""

import argparse
import hashlib
import json
import pathlib
import re
import sys

import numpy as np
import torch
from safetensors.numpy import save_file

MODEL_REPO = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
MODEL_REVISION = "85e237c12c027371202489a0ec509ded67b5e4b5"
IMAGE_DIGEST = "sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76"

SPEAKER = "ryan"
THINK_LANGUAGE = "English"
NOTHINK_LANGUAGE = "auto"

# The committed texts, with the slug each fixture tensor is named by.
TEXTS = [
    ("Hello, world.", "hello_world"),
    ("The quick brown fox jumps over the lazy dog.", "quick_brown_fox"),
    ("Text to speech.", "text_to_speech"),
    ("Good morning!", "good_morning"),
]

MODES = [("think", THINK_LANGUAGE), ("nothink", NOTHINK_LANGUAGE)]
LAYOUTS = [("streaming", False), ("non_streaming", True)]


class Captured(Exception):
    """The talker's generation call received its prompt; nothing else runs."""


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("tests/fixtures/custom-voice-0.6b/prompt"),
        help="directory the fixture is written to",
    )
    parser.add_argument("--model-dir", type=pathlib.Path, default=None,
                        help="a local checkpoint directory instead of the hub snapshot")
    parser.add_argument("--repo", default=MODEL_REPO)
    parser.add_argument("--revision", default=MODEL_REVISION)
    parser.add_argument("--image-digest", default=IMAGE_DIGEST)
    return parser.parse_args()


def load_reference(args):
    from qwen_tts import Qwen3TTSModel

    if args.model_dir is not None:
        model_dir = str(args.model_dir)
    else:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(args.repo, revision=args.revision)
    return Qwen3TTSModel.from_pretrained(model_dir, device_map="cpu", dtype=torch.float32)


class Recorder:
    """Every call the reference's prompt builder makes to an embedding table."""

    def __init__(self, model):
        self.model = model
        self.codec_calls = []
        self.text_calls = []
        self.request = {}
        self.talker = None
        talker = model.model.talker
        talker.get_input_embeddings().register_forward_hook(self._codec_hook)
        talker.get_text_embeddings().register_forward_hook(self._text_hook)

        original_generate = model.model.generate

        def generate(*args, **kwargs):
            self.request = {
                "input_ids": kwargs.get("input_ids", args[0] if args else None),
                "languages": kwargs.get("languages"),
                "speakers": kwargs.get("speakers"),
                "non_streaming_mode": kwargs.get("non_streaming_mode"),
            }
            return original_generate(*args, **kwargs)

        model.model.generate = generate

        def talker_generate(module, *args, **kwargs):
            self.talker = {
                name: kwargs[name].detach().cpu().clone()
                for name in ("inputs_embeds", "trailing_text_hidden", "tts_pad_embed")
            }
            raise Captured()

        type(talker).generate = talker_generate

    def _codec_hook(self, module, inputs, output):
        self.codec_calls.append(inputs[0].detach().cpu().clone())

    def _text_hook(self, module, inputs, output):
        self.text_calls.append(inputs[0].detach().cpu().clone())

    def run(self, text, language, non_streaming):
        self.codec_calls = []
        self.text_calls = []
        self.request = {}
        self.talker = None
        try:
            self.model.generate_custom_voice(
                text=text,
                language=language,
                speaker=SPEAKER,
                non_streaming_mode=non_streaming,
            )
        except Captured:
            pass
        else:
            raise AssertionError("the talker's generate was not reached")
        if self.talker is None:
            raise AssertionError("the talker's generate was not called")
        return self.talker


def classify_codec_calls(calls):
    """Split the codec embedding calls into the speaker id, the prefill list
    and the [pad, bos] pair the builder embeds."""
    speaker = None
    prefill = None
    pair = None
    for call in calls:
        shape = tuple(call.shape)
        values = [int(value) for value in call.reshape(-1).tolist()]
        if shape == ():
            speaker = values[0]
        elif len(set(values)) == 1:
            continue  # the non-streaming codec-pad block and the lone codec bos
        elif len(values) == 2 and pair is None:
            pair = values
        elif prefill is None:
            prefill = values
        else:
            raise AssertionError(f"unexpected codec embedding call of shape {shape}")
    if prefill is None or pair is None:
        raise AssertionError("the codec embedding calls do not carry the prefill and pad/bos")
    return speaker, prefill, pair


def _input_ids_of(recorder):
    raw = recorder.request["input_ids"]
    if isinstance(raw, (list, tuple)):
        raw = raw[0]
    return raw.reshape(-1).tolist()


def tracks(recorder, talker, text, non_streaming):
    """Assemble the token ids of both tracks for one captured prompt."""
    config = recorder.model.model.config
    input_ids = _input_ids_of(recorder)
    role = input_ids[:3]
    text_tokens = input_ids[3:-5]
    tts_bos = int(config.tts_bos_token_id)
    tts_eos = int(config.tts_eos_token_id)
    tts_pad = int(config.tts_pad_token_id)

    speaker, prefill, pair = classify_codec_calls(recorder.codec_calls)

    codec_start = list(prefill)
    if speaker is not None:
        codec_start.append(speaker)
    codec_start.extend(pair)  # [codec_pad, codec_bos]
    body_len = len(codec_start) - 1  # the streaming body stops short of codec_bos
    if body_len < 2:
        raise AssertionError(f"the codec prefill is too short: {codec_start}")

    if non_streaming:
        codec_ids = list(codec_start[:-1])  # ends at codec_pad
        codec_ids.extend([int(config.talker_config.codec_pad_id)] * (len(text_tokens) + 1))
        codec_ids.append(int(config.talker_config.codec_bos_id))
        text_ids = (
            role
            + [tts_pad] * (body_len - 1)
            + [tts_bos]
            + text_tokens
            + [tts_eos]
            + [tts_pad]
        )
        trailing_ids = [tts_pad]
    else:
        codec_ids = codec_start
        text_ids = role + [tts_pad] * (body_len - 1) + [tts_bos] + [text_tokens[0]]
        trailing_ids = text_tokens[1:] + [tts_eos]

    return {
        "text_ids": np.array(text_ids, dtype=np.int32),
        "codec_ids": np.array(codec_ids, dtype=np.int32),
        "trailing_ids": np.array(trailing_ids, dtype=np.int32),
    }


def check_against_capture(recorder, talker, ident, non_streaming):
    """Prove the assembled ids reproduce the reference's own embedding
    sequence before the fixture takes them."""
    embeddings = talker["inputs_embeds"].reshape(
        talker["inputs_embeds"].shape[1], talker["inputs_embeds"].shape[2]
    )
    trailing = talker["trailing_text_hidden"].reshape(
        talker["trailing_text_hidden"].shape[1], talker["trailing_text_hidden"].shape[2]
    )
    if embeddings.shape[0] != len(ident["text_ids"]):
        raise AssertionError(
            f"captured prompt has {embeddings.shape[0]} positions, the ids give {len(ident['text_ids'])}"
        )
    if trailing.shape[0] != len(ident["trailing_ids"]):
        raise AssertionError(
            f"captured trailing track has {trailing.shape[0]} rows, the ids give {len(ident['trailing_ids'])}"
        )

    module = recorder.model.model.talker
    text_embedding = module.get_text_embeddings()
    projection = module.text_projection
    codec_embedding = module.get_input_embeddings()
    device = next(text_embedding.parameters()).device

    def text_vectors(ids):
        quoted = torch.tensor([list(map(int, ids))], device=device, dtype=torch.long)
        with torch.no_grad():
            return projection(text_embedding(quoted))

    prefix = text_vectors(ident["text_ids"][:3])
    body_text = text_vectors(ident["text_ids"][3:])
    body_codec = codec_embedding(
        torch.tensor([ident["codec_ids"].tolist()], device=device, dtype=torch.long)
    )
    rebuilt = torch.cat([prefix, body_text + body_codec], dim=1)
    rebuilt_trailing = text_vectors(ident["trailing_ids"])

    prompt_gap = (rebuilt - embeddings.unsqueeze(0)).abs().max().item()
    trailing_gap = (rebuilt_trailing - trailing.unsqueeze(0)).abs().max().item()
    if prompt_gap > 1e-5 or trailing_gap > 1e-5:
        raise AssertionError(
            f"the assembled ids do not reproduce the capture: prompt gap {prompt_gap}, trailing gap {trailing_gap}"
        )


def main():
    args = parse_args()
    model = load_reference(args)
    recorder = Recorder(model)
    config = model.model.config

    reference_path = (
        pathlib.Path(__file__).resolve().parent.parent
        / "tests/fixtures/text-tokenizer/reference.json"
    )
    committed = [prompt["text"] for prompt in json.loads(reference_path.read_text())["prompts"]]
    committed_set = {text for text, _ in TEXTS}
    if set(committed) != committed_set:
        raise SystemExit(
            f"the committed text fixtures changed: {sorted(committed)} against {sorted(committed_set)}"
        )

    tensors = {}
    cases = []
    for text, slug in TEXTS:
        for mode, language in MODES:
            for layout, non_streaming in LAYOUTS:
                talker = recorder.run(text, language, non_streaming)
                ident = tracks(recorder, talker, text, non_streaming)
                check_against_capture(recorder, talker, ident, non_streaming)
                case = f"{slug}_{mode}_{layout}"
                tensors[f"{slug}_input_ids"] = np.array(
                    _input_ids_of(recorder), dtype=np.int32
                )
                tensors[f"{case}_text_ids"] = ident["text_ids"]
                tensors[f"{case}_codec_ids"] = ident["codec_ids"]
                tensors[f"{case}_trailing_ids"] = ident["trailing_ids"]
                tensors[f"{case}_prompt_embeddings"] = (
                    talker["inputs_embeds"].reshape(
                        talker["inputs_embeds"].shape[1], talker["inputs_embeds"].shape[2]
                    ).numpy().astype(np.float32)
                )
                tensors[f"{case}_trailing_embeddings"] = (
                    talker["trailing_text_hidden"].reshape(
                        talker["trailing_text_hidden"].shape[1],
                        talker["trailing_text_hidden"].shape[2],
                    ).numpy().astype(np.float32)
                )
                cases.append(
                    {
                        "name": case,
                        "text": text,
                        "slug": slug,
                        "mode": mode,
                        "language": language,
                        "layout": layout,
                    }
                )
                print(
                    f"{case}: text {len(ident['text_ids'])} ids, codec {len(ident['codec_ids'])} ids, "
                    f"trailing {len(ident['trailing_ids'])} ids, prompt {tensors[f'{case}_prompt_embeddings'].shape}"
                )

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "prompt.safetensors"
    save_file(tensors, str(path))

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    provenance = {
        "model_repo": args.repo,
        "model_revision": args.revision,
        "image_digest": args.image_digest,
        "reference": "qwen-tts==0.1.1",
        "speaker": SPEAKER,
        "dtype": "float32",
        "cases": cases,
        "shapes": {name: list(array.shape) for name, array in tensors.items()},
        "prompt_sha256": digest,
    }
    (args.out / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"wrote {path} sha256 {digest}")


if __name__ == "__main__":
    main()
