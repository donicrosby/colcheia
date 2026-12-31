# Talker reference logits

The CustomVoice 0.6B talker's per-step codebook-0 logits, captured from the
`qwen-tts` reference. The engine's talker decoder is checked against these
under teacher forcing: for the same code prefix the engine's logits must
match the reference's within this fixture's tolerance.

## The inputs

One fixed utterance — `Hello, this is a fixed reference utterance.` — spoken
as `ryan` in `English`, decoded greedily in non-streaming mode for six steps.
The reference is `qwen-tts` 0.1.1 running the checkpoint
`Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` at revision
`85e237c12c027371202489a0ec509ded67b5e4b5`, in fp32 on the CPU with one
thread.

`PROVENANCE.json` carries the exact inputs: the utterance, speaker, language
and decode settings, the tokenized prompt (`prompt_ids`), the codebook-0
tokens the reference decoded (`codec_ids`), the reference's own decoded frames
(`reference_frames`, the 16 codebooks of every step), and the container image
and model revision the capture ran against.

## The tensors

`talker.safetensors` holds f32 tensors under these names:

| tensor | shape | what it is |
|---|---|---|
| `prefill_inputs` | `[21, 1024]` | the composed input embedding sequence the talker's decoder consumed for the prompt |
| `step_inputs` | `[5, 1024]` | one row per decode step: the input embedding the decoder consumed at that step |
| `logits` | `[6, 3072]` | the codec head's raw output per step — the prefill's last position, then one row per decode step |
| `codec_ids` | `[6]` | the decoded codebook-0 tokens; the first five are the inputs of the five decode steps |
| `prompt_ids` | `[18]` | the tokenized prompt's text-side ids |

Decoding is greedy, so each step's token is the argmax of that step's logits
and every step but the last was fed back as the next input — the teacher-forced
path. The talker's code vocabulary is 3072.

## The tolerance

The reference is deterministic here: two runs of the generator, in separate
containers, produce the fixture byte for byte. Both runs of the command below
report

```
talker.safetensors sha256: 37e6300ca78b59066925321af38d137ca46a8836f2ee1eda30b1ca1095084254
PROVENANCE.json    sha256: 8c48d1bcc71bf7da7790c6873a2e1ae8b8d7d6aad588be4ae14370b48a8304b6
```

so the reference's noise floor — the largest absolute difference between two
runs on the same inputs — is `0`. The engine's comparison tolerance against
this fixture is the one the parity record states; the fixture's own floor is
exact equality.

## Regenerating it

The generator is `crates/colcheia-qwen3-tts/scripts/generate_talker_reference.py`.
Run it from the repository root; it writes the fixture back into this
directory and prints the two checksums.

```sh
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD:/repo" \
  -v "${HF_CACHE:?set HF_CACHE to a cache directory}:/hf" \
  -e HF_HOME=/hf -e OMP_NUM_THREADS=1 \
  python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 \
  bash -lc 'python -m venv /hf/venv &&
    /hf/venv/bin/pip install --no-cache-dir torch torchaudio \
      --index-url https://download.pytorch.org/whl/cpu &&
    /hf/venv/bin/pip install --no-cache-dir qwen-tts==0.1.1 &&
    /hf/venv/bin/python /repo/crates/colcheia-qwen3-tts/scripts/generate_talker_reference.py'
```

The model is fetched from the pinned revision on the first run and cached
under `HF_CACHE`. No test reads the network or this directory's provenance:
the test suite loads `talker.safetensors` alone.
