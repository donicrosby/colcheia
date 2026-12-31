"""Regenerate the text-tokenizer fixture.

The crate's text tokenizer is the checkpoint's byte-level BPE: it reads
`vocab.json`, `merges.txt` and the special tokens of `tokenizer_config.json`,
and the host test proves its ids against the reference processor's. This script
writes both halves of that proof into
`crates/colcheia-qwen3-tts/tests/fixtures/text-tokenizer/`:

- a small synthetic vocabulary (`vocab.json`), its merge order (`merges.txt`)
  and its special tokens (`tokenizer_config.json`), in the shape the Qwen
  checkpoints ship them: the vocabulary carries no special token and
  `tokenizer_config.json` carries them from the first id past it;
- a record (`config.json`) derived from the checkpoint's own fixture, with the
  text vocabulary, the position limit and the special ids the synthetic
  tokenizer has, plus the record fixture's `generation_config.json` and
  `speech_tokenizer/config.json`;
- `reference.json`, the ids the reference processor produces for a few plain
  sentences.

A person runs this to regenerate the fixture; the tests read the committed
files and never run it. It needs the reference processor at its pinned version
(`transformers==4.57.3`), whose `Qwen2TokenizerFast` builds the Qwen2
byte-level BPE from the same two files.

    python3 crates/colcheia-qwen3-tts/scripts/generate_tokenizer_fixtures.py
"""

import json
import os
import shutil

import tokenizers
import transformers
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

RECORD = "4.57.3"
TOKENIZER = "0.22.1"

HERE = os.path.dirname(os.path.abspath(__file__))
CRATE = os.path.dirname(HERE)
FIXTURE = os.path.join(CRATE, "tests", "fixtures", "text-tokenizer")
RECORD_FIXTURE = os.path.join(CRATE, "tests", "fixtures", "custom-voice-0.6b")

# The Qwen2 pre-tokenization: the Qwen2 split, then the byte-level alphabet.
PRETOKENIZE_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

# The tokens the Qwen checkpoints carry past their vocabulary: the end-of-text
# token, then the TTS markers the record names.
SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<tts_pad>",
    "<tts_text_bos>",
    "<tts_text_eod>",
]

# The special tokens the record names, in the order the fixture declares them.
RECORD_TOKEN_IDS = {
    "assistant_token_id": None,
    "im_start_token_id": "<|im_start|>",
    "im_end_token_id": "<|im_end|>",
    "tts_pad_token_id": "<tts_pad>",
    "tts_bos_token_id": "<tts_text_bos>",
    "tts_eos_token_id": "<tts_text_eod>",
}

# The sentences the fixture proves, and the corpus the vocabulary is trained on.
TEXTS = [
    "Hello, world.",
    "The quick brown fox jumps over the lazy dog.",
    "Text to speech.",
    "Good morning!",
]

CORPUS = TEXTS + [
    "assistant",
    "assistant",
    "assistant",
    "Hello",
    "world",
    "quick",
    "brown",
    "fox",
    "jumps",
    "lazy",
    "dog",
    "text",
    "speech",
    "good",
    "morning",
    "the",
    "over",
]

VOCABULARY = 620
POSITION_LIMIT = 64


def build():
    """Train the synthetic vocabulary and return it with its special ids."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(PRETOKENIZE_REGEX), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        CORPUS,
        trainers.BpeTrainer(
            vocab_size=VOCABULARY,
            special_tokens=[],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    return tokenizer


def write(tokenizer):
    """Write the fixture directory and return the reference ids."""
    shutil.rmtree(FIXTURE, ignore_errors=True)
    os.makedirs(os.path.join(FIXTURE, "speech_tokenizer"))
    tokenizer.model.save(FIXTURE)

    vocabulary = json.load(open(os.path.join(FIXTURE, "vocab.json")))
    first = max(vocabulary.values()) + 1
    ids = {token: first + index for index, token in enumerate(SPECIAL_TOKENS)}

    added = {}
    for token in SPECIAL_TOKENS:
        added[str(ids[token])] = {
            "content": token,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "single_word": False,
            "special": True,
        }
    json.dump(
        {
            "add_prefix_space": False,
            "added_tokens_decoder": added,
            "clean_up_tokenization_spaces": False,
            "model_max_length": POSITION_LIMIT,
            "tokenizer_class": "Qwen2Tokenizer",
        },
        open(os.path.join(FIXTURE, "tokenizer_config.json"), "w"),
        indent=1,
        sort_keys=True,
    )
    open(os.path.join(FIXTURE, "tokenizer_config.json"), "a").write("\n")

    for name in ("generation_config.json", "speech_tokenizer/config.json"):
        shutil.copy(os.path.join(RECORD_FIXTURE, name), os.path.join(FIXTURE, name))

    record = json.load(open(os.path.join(RECORD_FIXTURE, "config.json")))
    record["talker_config"]["text_vocab_size"] = first + len(SPECIAL_TOKENS)
    record["talker_config"]["max_position_embeddings"] = POSITION_LIMIT
    for field, token in RECORD_TOKEN_IDS.items():
        record[field] = ids[token] if token else vocabulary["assistant"]
    json.dump(record, open(os.path.join(FIXTURE, "config.json"), "w"), indent=1, sort_keys=True)
    open(os.path.join(FIXTURE, "config.json"), "a").write("\n")

    processor = transformers.Qwen2TokenizerFast.from_pretrained(FIXTURE)
    prompts = [
        {
            "text": text,
            "ids": processor(
                f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n",
                add_special_tokens=False,
            )["input_ids"],
        }
        for text in TEXTS
    ]
    json.dump(
        {"prompts": prompts}, open(os.path.join(FIXTURE, "reference.json"), "w"), indent=1
    )
    open(os.path.join(FIXTURE, "reference.json"), "a").write("\n")
    return vocabulary, ids, prompts


if __name__ == "__main__":
    assert transformers.__version__ == RECORD, (
        f"the reference processor is pinned at {RECORD}, this is {transformers.__version__}"
    )
    assert tokenizers.__version__ == TOKENIZER, (
        f"the tokenizer engine is pinned at {TOKENIZER}, this is {tokenizers.__version__}"
    )
    vocabulary, ids, prompts = write(build())
    print(f"vocabulary: {len(vocabulary)} ids, special tokens: {ids}")
    for prompt in prompts:
        print(f"{prompt['text']!r}: {prompt['ids']}")
