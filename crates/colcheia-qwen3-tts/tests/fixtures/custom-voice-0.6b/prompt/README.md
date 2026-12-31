# Reference prompt compositions

The reference talker's prompt builder, composed for the four committed text
fixtures (`../text-tokenizer/reference.json`), in both language conditions and
both track layouts. The capture is the reference's own: the tokenizer's ChatML
prompt ids, the configuration record's special ids and the speaker's codec id
enter the builder as they do at inference, and the composed tensors come back
from the builder's own embedding calls.

Source: `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` at revision
`85e237c12c027371202489a0ec509ded67b5e4b5`, through `qwen-tts==0.1.1`, fp32
CPU (`device_map="cpu"`, `dtype=torch.float32`).

Inputs: speaker `ryan`; language `English` for the think prefill (the named
language's codec id between the think-bos and think-eos ids) and `auto` for
the nothink prefill (the nothink id in place of a language id).

## What the fixture holds

`prompt.safetensors` carries the text tokenizer's ChatML prompt ids per text
and, per case, the ids of both tracks and the composed embedding sequence the
reference passed to the talker.

| tensor | shape | meaning |
| --- | --- | --- |
| `<slug>_input_ids` | `[n]` | the tokenizer's ChatML prompt ids: the three-id assistant prefix, the text tokens, the five-id closing suffix |
| `<case>_text_ids` | `[3 + body]` | the text track's ids for the prompt positions: the assistant prefix followed by the aligned body |
| `<case>_codec_ids` | `[body]` | the codec track's ids for the aligned body |
| `<case>_trailing_ids` | `[trailing]` | the text track's ids after the prompt |
| `<case>_prompt_embeddings` | `[3 + body, 1024]` | the composed input embeddings the reference passed to the talker: the text-only prefix, then the two tracks added position by position |
| `<case>_trailing_embeddings` | `[trailing, 1024]` | the trailing text track's embeddings, one row per generated frame |

The case name is `<slug>_<mode>_<layout>` with mode `think` or `nothink` and
layout `streaming` or `non_streaming`. `<slug>` is the text's short name:
`hello_world`, `quick_brown_fox`, `text_to_speech`, `good_morning`.

The two layouts:

- **streaming** — the tracks are aligned position by position: the codec
  prefill (think id or nothink id, think-bos, the language id when named,
  think-eos, the speaker id, codec pad) runs against the text pad id, the codec
  pad against the text bos, and the codec bos against the text's first token;
  the remaining text tokens and the text eos follow in `trailing_ids`. The
  body is as long as the codec prefill including the codec bos (7 for think,
  6 for nothink).
- **non-streaming** — the whole text track is laid down first: the same
  prefill prefix, then the text tokens and the text eos against the codec pad,
  then the text pad against the codec bos; `trailing_ids` is the single text
  pad id.

| case | text_ids | codec_ids | trailing_ids | prompt_embeddings | trailing_embeddings |
| --- | --- | --- | --- | --- | --- |
| `hello_world_think_streaming` | 10 | 7 | 4 | 10 | 4 |
| `hello_world_think_non_streaming` | 15 | 12 | 1 | 15 | 1 |
| `hello_world_nothink_streaming` | 9 | 6 | 4 | 9 | 4 |
| `hello_world_nothink_non_streaming` | 14 | 11 | 1 | 14 | 1 |
| `quick_brown_fox_think_streaming` | 10 | 7 | 10 | 10 | 10 |
| `quick_brown_fox_think_non_streaming` | 21 | 18 | 1 | 21 | 1 |
| `quick_brown_fox_nothink_streaming` | 9 | 6 | 10 | 9 | 10 |
| `quick_brown_fox_nothink_non_streaming` | 20 | 17 | 1 | 20 | 1 |
| `text_to_speech_think_streaming` | 10 | 7 | 4 | 10 | 4 |
| `text_to_speech_think_non_streaming` | 15 | 12 | 1 | 15 | 1 |
| `text_to_speech_nothink_streaming` | 9 | 6 | 4 | 9 | 4 |
| `text_to_speech_nothink_non_streaming` | 14 | 11 | 1 | 14 | 1 |
| `good_morning_think_streaming` | 10 | 7 | 3 | 10 | 3 |
| `good_morning_think_non_streaming` | 14 | 11 | 1 | 14 | 1 |
| `good_morning_nothink_streaming` | 9 | 6 | 3 | 9 | 3 |
| `good_morning_nothink_non_streaming` | 13 | 10 | 1 | 13 | 1 |

The `<slug>_input_ids` lengths are 12, 18, 12 and 11 for `hello_world`,
`quick_brown_fox`, `text_to_speech` and `good_morning`.

## How it was captured

`scripts/generate_prompt_reference.py` drives the reference's
`Qwen3TTSModel.generate_custom_voice` once per text, language and layout.
Forward hooks on the talker's text and codec embedding tables record the id
tensors the builder embeds; a stub on the talker's generate call captures the
composed `inputs_embeds` and `trailing_text_hidden` it would have run on. The
script then rebuilds the composed sequence from the ids it assembles through
the same embedding tables and projections and refuses to write the fixture
unless the rebuilt sequence matches the captured one.

## Reproducing it

Run in a CPU container with the pinned image (`python:3.12-slim` at
`sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76`),
a Hugging Face cache holding the pinned revision, and the reference package:

```sh
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD:/repo" \
  -v "${HF_CACHE:?set HF_CACHE to a cache directory}:/hf" \
  -e HF_HOME=/hf -e OMP_NUM_THREADS=1 \
  -w /repo/crates/colcheia-qwen3-tts \
  python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 \
  bash -lc 'python -m venv /hf/venv && /hf/venv/bin/pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cpu && /hf/venv/bin/pip install --no-cache-dir qwen-tts==0.1.1 && /hf/venv/bin/python scripts/generate_prompt_reference.py'
```

The capture is deterministic: two runs write byte-identical files. Checksums
of the committed fixture:

- `prompt.safetensors` sha256 `0a2062c6aeded1dde93a0c3c2a8578a0b6df887dc555d1fccaa01a47b3d412fe`
- `PROVENANCE.json` sha256 `77e30cb2962feed3dfb62a34ab7a22bee909eff4b2b4e6d325f1014b8b096d47`

`PROVENANCE.json` names the revision, the speaker, the cases and every
tensor's shape. No test reads the network or the cache: the test suite loads
`prompt.safetensors` alone.
