# Design: `decode-identity`

## The decision list

The change carries five decisions, each a task group in `tasks.md`:

1. **Token ids per arm.** The raw records each arm's generated token ids per
   repetition — the ids, their count, the last token id, the stop reason (end
   token or length cap) — for the baseline and the candidate alike.
2. **Decode-settings parity.** The baseline call receives the reference's
   every-step and first-step suppression; whatever the library cannot express is
   stated in the record.
3. **Voice fixtures, in the golden discipline.** Two: a public-domain human
   recording that carries its transcript, and a passage synthesized by Kokoro
   through the local model proxy whose input text is its transcript. Each carries
   the audio, the frontend mel, the fp32 reference greedy decode that ends with the
   end token by itself, the fp32/f16 agreement, and the transcript with its sha256.
4. **The decoder line on each voice fixture**, under the measurement spec, plus
   token identity between the arms; the record states whether the implementations
   agree token for token on natural speech.
5. **The transcripts are carried to be used.** The record states each arm's decoded
   text against the fixture transcript as word-level agreement — a description,
   not a benchmark score. This reading of "public domain audio with transcripts"
   is kept at full scope; nothing below narrows it.

Out of the change, never proposed: graph capture or replay (banned on this
device); any change to the engine's suppression, length cap or numerics made to
force agreement; widening a numerics bound; committing raw run files; beam search
(its own active change); the synthetic fixture (unchanged, its run to the cap
included).

## Facts, each with its source and date

All read or re-run 2026-12-08. Repo paths are relative to the repository root.

- **VERIFIED** — the baseline call passes no suppression: `git grep -n -i suppress
  main -- crates/colcheia-whisper/scripts/rtf_baseline.py` prints nothing (exit 1);
  `greedy_decode` calls `generate` with `beam_size=BEAM_SIZE` (1),
  `max_length=MAX_LENGTH` (448), `return_scores=False` (line 79–85).
- **VERIFIED** — the installed library: ctranslate2 4.8.2, faster_whisper 1.2.1
  (read from the baseline's pinned image). `Whisper.generate`'s signature carries
  `suppress_blank: bool = True`, `suppress_tokens: Optional[List[int]] = [-1]`,
  `max_length: int = 448`, `return_logits_vocab: bool = False`, and no
  `suppress_sequences` parameter.
- **VERIFIED** — CTranslate2 tag v4.8.2 `src/models/whisper.cc`: line 303
  `decoding_options.max_length = std::min(total_max_length / 2, total_max_length -
  start_step);`; line 309 `include_eos_in_hypotheses = false`; lines 311–318 a
  `suppress_tokens` entry of `-1` expands to the converted model's `suppress_ids`;
  lines 320–323 `suppress_blank` adds the converted model's `suppress_ids_begin`.
  Read from `https://raw.githubusercontent.com/OpenNMT/CTranslate2/v4.8.2/src/models/whisper.cc`.
- **VERIFIED** — the baseline's effective bound is half the engine's: with
  `max_length` 448 and the four-token prompt, `start_step` is 3 (the prompt less
  its last token is fed via `forward_prompt`, `whisper.cc:265–291`), so the
  generated bound is `min(224, 445) = 224`; the engine generates 444 (448 less the
  prefix). The session of 2026-12-08 recorded baseline 221, 224, 224, 224, 224 and
  engine 444 in every repetition. No prior record stated the bound.
- **VERIFIED** — the three suppression lists are equal: the golden record's
  `suppress_tokens`, the checkpoint generation config's `suppress_tokens` and the
  converted baseline model's `suppress_ids` are the same 88 ids; the first-step
  lists are `[220, 50257]` in both (the space and the end token); end token 50257;
  `max_length` 448; forced prefix `[50258, 50259, 50360, 50364]`
  (`golden/PROVENANCE.json`, the checkpoint generation config, the converted
  model config; re-run 2026-12-08).
- **VERIFIED** — the engine's rule: `greedy_decode_with`
  (`crates/colcheia-whisper/src/decoder/generate.rs:124–162`) primes the prefix,
  suppresses `suppress_tokens` every step and `begin_suppress_tokens` only when
  `tokens.len() == forced_prefix.len()` (the first generated step), breaks ties to
  the lowest id, and stops on the end token or at `max_length` (prefix included).
  The reference's loop is the same (`scripts/make_golden.py:232–267`,
  `suppression_lists` at 223).
- **VERIFIED** — the synthetic fixture is seeded noise: `build_mel` is
  `torch.randn` from seed 20261202 (`scripts/make_golden.py:159–162`); the
  reference greedy output is 444 tokens after the prefix, every one token 1097
  (`...`), identical at fp32 and f16, no end token — the cap
  (`golden/PROVENANCE.json`, re-run 2026-12-08).
- **VERIFIED** — what each arm records today: the decoder-line timing records carry
  `generated` and nothing of the tokens (`scripts/run_rtf_measurement.py:570,587`);
  the candidate's decode sample carries `generated`, `transcript`, `stop`
  (`eos`/`max_length`/`other`) but not the ids (`src/bin/rtf.rs:825–911,1022`); the
  runner fixes the mel both arms read through `WHISPER_GOLDEN_INPUT`
  (`run_rtf_measurement.py:250`), which both the candidate (`rtf.rs:432–435`,
  `golden_path`) and the baseline (`rtf_baseline.py:24`) read.
- **VERIFIED** — the conformance binary finds its fixture through
  `CONFORM_GOLDEN_DIR` (`src/bin/conform.rs:1346–1347`, default `golden`);
  `decoder_greedy` (line 1140) runs the engine encoder on `mel_input_f16.npy`
  (`encoder_output`, line 509–521) and compares the post-prefix tokens with
  `decoder_greedy_fp32.npy` — it reads only those two arrays from the golden dir.
- **VERIFIED** — the pinned reference image (digest
  `sha256:f1c387503d65dd3974494a14d0705965eae9ea6823e376e0e414894523b3f697`) offers a
  CPU-only container soundfile 0.13.1, torchaudio, ffmpeg and ffprobe; no librosa,
  scipy or sox; a process at uid 1000 needs `USER` set (torch reads the user name
  at import). torch 2.10.0+rocm7.13.0a20260513, transformers 4.57.3, numpy 2.2.6.
- **VERIFIED** — the synthesis route: the local model proxy (LiteLLM 1.112.2)
  serves `kokoro-fastapi/kokoro` in mode `audio_speech`; `POST /v1/audio/speech`
  with `{"model":"kokoro-fastapi/kokoro","input":<text>,"voice":"af_heart",
  "response_format":"wav","speed":1.0}` returns a WAV: mono, 24000 Hz, 16-bit,
  streamed with a placeholder data size (the payload is everything after the
  44-byte header). Proven 2026-12-08 (http 200, 138734 bytes, 2.89 s for the probe
  sentence). Two calls with one request gave different bytes (138734 and 138710):
  the audio is not reproducible call to call. The service is a CPU container whose
  image tag is not pinned to a digest; its digest is resolved at generation. The
  model weights are Apache-2.0 (Kokoro-82M model card, read 2026-12-08).
- **VERIFIED** — the human fixture's source and licence (read 2026-12-08):
  LibriSpeech (openslr.org/12) is "derived from read audiobooks from the LibriVox
  project, and has been carefully segmented and aligned", "License: CC BY 4.0";
  `test-clean.tar.gz` is 346,663,984 bytes, md5 `32fa31d27d2e1cad72775fee3f4849a9`
  (published `md5sum.txt`, checked against the downloaded archive). LibriVox:
  "Librivox donates its recordings to the public domain" (about-librivox); "All
  texts in the LibriVox project are in the Public Domain. All LibriVox recordings
  will also be in the Public Domain." (about-recording); "our files are free and
  public domain in the USA, but not necessarily everywhere in the world"
  (about-listening-to-librivox); "there is no need to credit LibriVox, although of
  course we much prefer if you do credit us" (public-domain). The corpus asks for
  attribution (CC BY 4.0); the recordings underneath are LibriVox's.
- **VERIFIED** — the chosen human clip: `1221-135767-0000`, 24.85 s (397600 samples
  at 16000 Hz), mono 16-bit FLAC, 500040 bytes, sha256
  `3c2a567579ba2887aceba70a639f5ef78fbd75e896c4ee1f1af417697ceb9079`. Transcript
  (LibriSpeech normalizes to upper case, no punctuation): "HESTER PRYNNE WENT ONE
  DAY TO THE MANSION OF GOVERNOR BELLINGHAM WITH A PAIR OF GLOVES WHICH SHE HAD
  FRINGED AND EMBROIDERED TO HIS ORDER AND WHICH WERE TO BE WORN ON SOME GREAT
  OCCASION OF STATE FOR THOUGH THE CHANCES OF A POPULAR ELECTION HAD CAUSED THIS
  FORMER RULER TO DESCEND A STEP OR TWO FROM THE HIGHEST RANK HE STILL HELD AN
  HONOURABLE AND INFLUENTIAL PLACE AMONG THE COLONIAL MAGISTRACY". From The Scarlet
  Letter (Nathaniel Hawthorne, 1850, public domain), LibriVox speaker 1221. Chosen
  from 83 test-clean clips in the 20–30 s band for its clear ordinary prose.
- **VERIFIED** — the acceptance probe, re-run 2026-12-08, CPU only through the
  pinned reference image's transformers 4.57.3 (greedy, fp32, the engine's
  four-token prompt, timestamps off; command form `model-decode.sh <extracted
  test-clean dir> <scratch dir> <utterance id>...`): `1221-135767-0000` decodes to
  83 tokens including the end token and ends on it; `4507-16021-0047` (34.95 s,
  77 transcript words) decodes to 69 tokens and ends on the end token after 55
  words, skipping the clip's tail; `4077-13754-0012` (22.09 s, 59 words) decodes to
  74 tokens, ends on the end token, and writes `$300` and `six months'` where the
  transcript says THREE HUNDRED DOLLARS and SIX MONTHS. The probe's own in-order
  count (case and punctuation folded, apostrophes kept) stalls at the first
  difference: 17 of 72, 12 of 77 and 16 of 59 words matched, its closing check
  true, false, true. It is a diagnostic, not the acceptance figure.
- **VERIFIED** — the coverage rule's figures on those decodes, computed 2026-12-08
  by a host-only stdlib reference implementation of the rule the acceptance
  section defines (the fixture stage implements it from the delta):
  `1221-135767-0000` covers 72 of 72 normalized words, 71 exact and one
  substitution (she→he), closing true — accepted; `4507-16021-0047` covers 55 of
  77, 52 exact and three substitutions (day→today, morrow→tomorrow twice), 22
  uncovered, closing false — rejected; `4077-13754-0012` covers 60 of 60
  normalized words: the two mid-word apostrophe splits add two words and the
  numeral fold removes one, giving the transcript 60 against the corpus's 59 raw;
  the currency rewrite makes the decode 60 normalized words as well, closing true —
  accepted.
- **VERIFIED** — the replacement band re-derived 2026-12-08 from the corpus rows:
  83 test-clean clips at 20–30 s; the chosen clip is 11th of the 83 in
  lexicographic utterance-id order.
- **VERIFIED** — the baseline's returned `sequences_ids[0]` carries the generated
  ids only: neither the prompt nor the start token leads it. Observed 2026-12-08
  (local; the probe log's UTC clock reads 2026-12-09 00:10), CPU only, on the
  synthetic golden mel, with the call the repository's baseline script makes
  (`generate` with `prompts=[the forced prefix]`, `beam_size=1`, `max_length=448`,
  `return_scores=False`): the returned sequence was 224 ids, its first eight
  `[1097, 1097, 1097, 1097, 1097, 1097, 1097, 1097]`, `starts_with_prompt=False`,
  `starts_with_start_token_only=False`, every id 1097, last id 1097, no end token
  present. Its length is the library's own generated bound after the four-token
  prompt, 224, seen here and not only read. This decode never emits the end token
  (the bound cuts it), so it observes nothing about the end token's exclusion; that
  exclusion stays VERIFIED by the source read (`whisper.cc:309`,
  `include_eos_in_hypotheses=false`, CTranslate2 v4.8.2). Limit of the observation:
  the library was the upstream PyPI wheel of the same version (ctranslate2 4.8.2),
  installed into a throwaway venv inside the baseline's speakeasy image
  (`ghcr.io/donicrosby/speakeasy`, run at digest
  `sha256:ed64d44ccf5159e35aec4e2de7e86ceb489bdd1b53cf9a0d4f6b66647946cf4e`) and run
  on the CPU in float32; the image's own build of the library has no CPU matrix
  kernel (a first attempt in it failed with `No SGEMM backend on CPU`). The same
  version and the same library code decide the layout; the image's own build is
  observed only in the device stage, where the first baseline run prints
  `sequences_ids[0][:8]`.
- **ASSUMED** — the synthesized passage's exact duration and byte count: not
  measured (the audio is made once at the fixture stage). Estimate from the probe's
  rate (13 words / 2.89 s ≈ 4.5 words/s): the ~70-word passage below runs ≈ 15–16 s,
  ≈ 0.73 MiB of 24 kHz 16-bit WAV. The fixture stage records the measured bytes and
  sha256; the estimate is arithmetic, never a recorded figure.
- **ASSUMED** — the 24 kHz→16 kHz resample's exact output: torchaudio is present
  (VERIFIED) and deterministic on CPU at a pinned version, but the resampled
  waveform's bytes are not measured until the fixture stage; the regeneration
  asserts the derived mel's sha256, so a resample drift stops.

## The deltas, per capability

- **rtf-measurement** — seven ADDED requirements: token ids per arm; suppression
  parity stated and checked; the effective length bound stated beside the counts;
  the fixture as an argument; token identity; text against the transcript; the
  untimed first-difference diagnostic. No MODIFIED: the existing interleaving
  requirement's "using `config.max_length` for the length cap" stays true under
  decision (i) below, and the archived generated-count requirement is extended,
  not restated.
- **conformance-harness** — five ADDED requirements: the two voice sets and their
  committed files; voice provenance; regeneration that asserts every hash; the
  acceptance rule; `decoder-greedy` against each voice set. No MODIFIED: the
  existing requirements name the synthetic set's root arrays or its dated
  regeneration, all unchanged.
- **greedy-decoding** — no delta. The check: all nine requirements were read
  against the change. The engine's suppression, length cap, tie rule, stop rule,
  prefix, tokenizer and transcript identity are untouched. The two fixture-specific
  statements — the "Cap reached on the committed fixture" scenario (444 tokens, no
  end token) and the transcript body's "on the committed fixture the transcript is
  1776 characters" with its sha256 — name the synthetic set at the golden root,
  which this change leaves byte-identical; the voice fixtures are additional sets
  under `golden/voice/`, named distinctly in the conformance delta, and make no
  claim on those statements. No requirement reads false after the change. The
  amendment's additive observer keeps this true: `greedy_decode` and
  `greedy_decode_with_length` keep their signatures and pass no observer, and the
  loop's numerics, kernels and read-back are unchanged (the observer boundary in the
  diagnostic section).

Every existing requirement in the two extended specs stays byte-identical; the
fold is proven in a scratch copy before the change is handed off (see below).

## The baseline's length bound — decision (i)

The baseline arm keeps `config.max_length` (448) and the library's own generated
bound (224 after the prompt). Every record states that bound beside each arm's
count, so a length difference is read as the two systems' own bounds.

Reason: the measurement spec's interleaving requirement already pins the baseline
to "using `config.max_length` for the length cap", and the line as specified —
each system's own greedy transcription of the same mel, end to end — is a
legitimate measurement that stays. The defect was never the bound but its absence
from the record; stating it repairs the defect without changing the arm. On the
voice fixtures both arms end at the end token well before either bound (a 25 s
clip decodes to roughly 80–100 tokens), so the bound difference does not touch the
token-identity question this change exists to answer.

Discarded alternative (ii): give the baseline the engine's room. Under the
library's rule that takes `max_length = 888` (`min(888/2, 888-3) = 444` generated),
and the model's 448 positions still hold (4 prompt + 444 generated = 448). But the
timed call would then measure a baseline given the engine's room, not its own
greedy transcription — a different arm. The interleaving requirement's length-cap
clause would have to be restated, which is a project decision, not a change made
silently here. **Open question (project decision):** whether a same-room baseline
variant is ever wanted as a separate diagnostic; it is not proposed by this
change, and nothing here depends on it.

## Parity, operationally

The three lists are equal today (VERIFIED). The implementation proves it on every
run:

- The baseline call passes `suppress_tokens=<the reference's 88-id list>` explicitly
  (read from `golden/PROVENANCE.json`, not hardcoded) and `suppress_blank=True`.
  The library applies the converted model's `suppress_ids_begin` through
  `suppress_blank`; that list is asserted equal to the reference's
  `begin_suppress_tokens` (`[220, 50257]`).
- The baseline's `ready` record carries `suppress_tokens_len`,
  `suppress_tokens_sha256`, `begin_suppress_tokens_len`,
  `begin_suppress_tokens_sha256`, `max_length` and the effective generated bound.
- The runner compares the applied lists' hashes against the reference's recorded
  lists and **refuses the session** on any mismatch (fail-closed: a parity lane
  that proceeds on mismatched suppression measures nothing). The refusal names the
  differing list and both hashes.
- `Whisper.generate` at 4.8.2 exposes no `suppress_sequences` and no independent
  first-step-list argument; the reference applies only per-token suppression, so
  the three lists are fully expressed and nothing is missing. The record states
  this limit explicitly.

## Token identity, operationally

Per repetition, from the two arms' post-prefix generated ids:

- The candidate's decode sample gains raw `token_ids` = `tokens[prefix.len()..]`
  (including the end token when emitted, as `rtf.rs` already slices). The
  baseline's sample carries its returned `sequences_ids[0]` verbatim, and that
  sequence **is** the post-prefix generated ids (the VERIFIED layout fact above):
  the runner takes it as such — nothing is stripped — and asserts the layout it
  was pinned to. A sequence that begins with the prompt, or with the start token
  alone, is a different layout, and the runner refuses the session and names the
  first eight ids. The end token is already excluded by the library
  (`include_eos_in_hypotheses=false`). The layout assertion
  (`assert_baseline_layout`) and its host test replace the prompt alignment the
  first draft assumed.
- Identity compares distinct `transcription_ids`: derive them from post-prefix
  `token_ids` by stripping a trailing candidate end token (its presence remains in
  that arm's stop reason); the baseline's returned `token_ids` already omit it. If
  one transcription is a proper prefix of the other, `identical_leading` is their
  common length, `first_difference` is null, and `identical` is false.
- A pure function `token_identity(candidate_ids, baseline_ids)` returns
  `identical` (bool), `identical_leading` (count), `first_difference` (index with
  both ids, or null when one transcription is a prefix of the other), and each
  arm's `stop`. It needs no device; a host test covers identical transcription
  tokens with a candidate end-token tail, a mid-sequence difference, a leading
  difference, an unequal-length prefix pair, and a cap-cut arm.
- The baseline's stop reason is derived: `eos` when its generated count is below
  the library's effective bound, `max_length` when at the bound (the end token is
  excluded from the returned ids, so the count against the bound is the signal).
  An end token emitted on the last allowed step is indistinguishable from a cap cut
  and also derives as `max_length`; when that distinction matters, the untimed
  diagnostic can settle the stop. The candidate's stop comes from its sample
  (`eos`/`max_length`/`other`).
- A decode cut by a length cap is reported with its stop reason, never as a
  disagreement of transcription. The record's one-sentence result states whether
  the arms agree token for token, the identical leading count, and the first
  difference with both ids if any, each arm's stop reason beside it.

## The untimed first-difference diagnostic — decided yes

After the timed repetitions, one untimed call per arm records the leading
candidates and the gap between the top two around the first differing index (and
its neighbours): the engine from its read-back logits through an additive observer
in the decode loop (below), the baseline through `return_logits_vocab=True`
(per-step raw logits captured after suppression and before log-softmax; VERIFIED by
CTranslate2 v4.8.2 `src/decoding.cc:866–877` and `:907`, the step of the greedy
search that `beam_size == 1` runs (`GreedySearch::search`, chosen at `:1078–1079`; the
beam search's equivalent lines are `527–545`; read again 2026-12-09)
([source](https://raw.githubusercontent.com/OpenNMT/CTranslate2/v4.8.2/src/decoding.cc)).
Log-softmax subtracts one scalar per step from every vocabulary value, preserving
rankings and top-two gaps. The diagnostic is a distinct operation, never inside a
timed repetition's sync brackets, and changes none of the engine's suppression,
length cap or numerics.

**Where the engine's read-back logits come from — the observer boundary (decided
2026-12-08).** The loop reads the full logits each step, but no caller can see them:
`greedy_decode_with` (`crates/colcheia-whisper/src/decoder/generate.rs`) receives
each step's logits from its scoring closure as a vector of `f32` values — the same
vector `argmax_suppressed` scans — and drops it after the argmax; the two public
entry points, `greedy_decode` and `greedy_decode_with_length`, return the tokens
only (VERIFIED, read on `main` 2026-12-08). The earlier sentence "the loop already
reads the full logits each step" was true of the loop and false of every caller.
The diagnostic gets them through an additive observer in that file:

- A new public entry point `greedy_decode_observed` runs the same loop with a
  per-step observer: a callback receiving the step index (the number of tokens
  generated so far) and that step's read-back logits, untransformed — exactly what
  the argmax receives.
- `greedy_decode` and `greedy_decode_with_length` keep their signatures and pass no
  observer. The production path — the conformance harness's greedy check and the
  timed decode — runs the code it ran before: no numerics, kernel or read-back
  changes. The device stage shows the goldens unchanged and says so.
- The diagnostic's leading-two scan uses the loop's own suppression rule through
  one helper function in that file — the every-step list, the first-step list on
  the first step, non-finite values skipped, the lowest id winning a tie. The rule
  is never written a second time in a binary; the helper is where the diagnostic
  reads it.
- The timed decode never passes an observer; the diagnostic's call is a distinct
  operation outside every timed repetition.
- The loop's unit tests (host-only, synthetic logits through the scoring closure as
  the existing tests do) pin three things: with and without an observer the tokens
  are identical; the observer sees at each step the same vector the argmax saw; the
  helper's leading two honour the suppression and the tie rule.

Reason for the boundary: the diagnostic needs the loop's own per-step read-back
logits, and the loop is the only place that has them. An observer added beside the
existing entry points keeps the production path the code it ran, where widening an
existing signature would put every caller — including the timed decode — on a new
path. Discarded alternatives: returning the logits from `greedy_decode` /
`greedy_decode_with_length` (changes the production signature and every caller); a
second decode loop written in the diagnostic binary (a second copy of the
suppression, tie and stop rules that drifts from the engine's); re-deriving the
logits from a second forward per step (doubles the device work and observes a
recomputation, not the read-back the argmax used).

Reason: it is what turns "they differ" into "they differ here, by this much" — a
bare identity result cannot distinguish a one-ulp rounding divergence from a
genuine transcription error, and the gap between the leading candidates at the
first difference is exactly that discriminator. It is untimed, so it costs the
timing nothing, and host-cheap. If the arms agree token for token there is no first
difference and the diagnostic records that fact (no divergence to localize).

## The voice fixtures

Layout: `golden/voice/librispeech-scarlet-letter/` (human) and
`golden/voice/kokoro-pride-and-prejudice/` (synthesized). The synthetic set at the
golden root is unchanged.

Committed per fixture, and the byte derivation (128 mel bins × 3000 frames, the
checkpoint's own dimensions, VERIFIED from the existing `mel_input_f16.npy`):

- Human: the original FLAC `1221-135767-0000.flac` (500040 bytes, measured),
  `mel_input_f16.npy` (128×3000×2 + 128-byte header = 768128 bytes),
  `decoder_greedy_fp32.npy` and `decoder_greedy_f16.npy` (int64 ids, ≈ 1 kB each),
  `transcript.txt` (≈ 330 bytes). Total ≈ 1.21 MiB.
- Synthesized: the returned WAV (24 kHz mono 16-bit; ≈ 0.73 MiB estimated, exact
  bytes not measured until the fixture stage), `mel_input_f16.npy` (768128 bytes),
  the two greedy-id arrays (≈ 1 kB each), `transcript.txt` (the input text,
  ≈ 400 bytes). Total ≈ 1.47 MiB estimated.
- Both together add ≈ 2.7 MiB to the ≈ 23 MB golden directory. The waveform is
  never committed as float32 by default: the human clip stays compressed FLAC, the
  synthesized stays 16-bit WAV.

Derived at regeneration and sha256-asserted, **not** committed (no voice sub-test
reads them): the f32 waveform, the fp32 and fp64 frontend log-mel, the fp32 and f16
encoder outputs. The committed frontend mel is `mel_input_f16.npy` — the array
both decoder-line arms and `decoder-greedy` read. The encoder-side sub-tests
(`golden`, `frontend`, `property`, the teacher-forced and cache set) stay on the
synthetic set; extending them to voice would commit the fp32 encoder output
(≈ 7.3 MiB a fixture) for no decode-identity gain, and is out of scope.

The transcript file: `transcript.txt`, UTF-8, the fixture's transcript verbatim
(the human clip's LibriSpeech upper-case text; the synthesized passage's input
text). Its sha256 is recorded.

The synthesized fixture's text, voice and speed (fixed here; the audio is made once
at the fixture stage): the opening two sentences of Pride and Prejudice (Jane
Austen, 1813, public domain) —

> It is a truth universally acknowledged, that a single man in possession of a
> good fortune, must be in want of a wife. However little known the feelings or
> views of such a man may be on his first entering a neighbourhood, this truth is
> so well fixed in the minds of the surrounding families, that he is considered as
> the rightful property of some one or other of their daughters.

Voice `af_heart` (a stock voice, never one made to imitate a person), speed 1.0,
`response_format` wav. The input text is the transcript.

`golden/PROVENANCE.json` gains a `voice` section. For each fixture: the source URL,
the licence URL and the licence sentence read with its date, the attribution the
licence requires, the sha256 of every committed array and of the transcript, and
`cpu` for every device. Human-specific: the corpus URL openslr.org/12, CC BY 4.0
and its attribution, the LibriVox public-domain sentence and its US-only limit, the
archive md5 `32fa31d27d2e1cad72775fee3f4849a9`, the clip id, duration 24.85 s,
sample rate 16000 Hz, the FLAC sha256. Synthesized-specific: the model
`kokoro-fastapi/kokoro` and Apache-2.0, the service image digest resolved at
generation, the voice `af_heart`, speed 1.0, the request JSON's sha256, the audio's
sha256, the resample method and version. Both: the fp32 reference decode ending
with the end token, the f16 decode and whether the two agree, both greedy lengths,
and the acceptance figures (the coverage counts, the closing check and the
acceptance verdict, named in the acceptance section).

## What is reproducible and what is an input

- The human clip's bytes are reproducible from the published archive (md5
  verified). The committed FLAC is the archive's own bytes; the regeneration
  asserts its sha256 and derives every array from it.
- The synthesized audio is not reproducible call to call (two calls, different
  bytes), so it is an **input** with a recorded sha256. The regeneration asserts
  that sha256 and regenerates every derived array byte for byte from the committed
  audio, in `make_golden.py`'s discipline: a drifted regeneration stops naming the
  field. It never re-synthesizes.
- The 24 kHz→16 kHz resample uses torchaudio (present in the pinned image) at a
  recorded version; the resampled waveform and the mel are derived and
  sha-asserted, so a resample drift across versions stops the regeneration.

## The acceptance rule for a fixture

A voice fixture is accepted only on two proofs and a closing check: its fp32
reference greedy decode ends with the end token (50257) before the 448-position
cap — a real transcription, not a run to the cap; its text covers the transcript
under the coverage rule below; and the transcript's last three words end the
decode. The f16 clause stands as decided: the f16 decode's agreement with fp32 is
recorded (`f16_matches_fp32`, both greedy lengths); a fixture whose f16 decode
disagrees is **replaced**; if a replacement is not available it is kept with the
disagreement stated in the record and the provenance and **excluded from the f16
token-identity comparison** — a disagreeing f16 decode is never a silent oracle.
The fp32 decode remains the token-identity reference regardless.

The fixture stage's own reference loop decides acceptance. The probe figures in
the facts section are design evidence that the chosen clip passes and that the
rule catches the early stop; they are not the repository's reference loop.

### The coverage rule

One shared definition, `scripts/voice_text.py` (stdlib only), imported by the
acceptance check in `make_golden.py` and the word-agreement function in
`run_rtf_measurement.py` — one function used by two scripts, never one definition
written twice: two copies of a normalization drift, and the record's agreement
figure and the acceptance figure must describe the same text the same way. Each
script imports it as a sibling module (each runs with `scripts/` as its own
directory, the generator inside the CPU-only container with the crate mounted).

Normalization, applied to the decode's text and the transcript alike:

1. Lower case.
2. Currency rewrite: a currency symbol immediately before a digit run becomes the
   unit word immediately after the run — the pinned table `$`→dollars, `£`→pounds,
   `€`→euros, `%`→percent; `$300` becomes `300 dollars`. A digit run keeps its
   internal commas and decimal points (`1,000` is one run).
3. Punctuation removal: every character outside `[a-z0-9 ]` becomes a space,
   apostrophes included — `six months'` becomes `six months`, `MAN'S` becomes
   `man s`. No contraction expansion: a contraction against its expansion is a
   substitution, covered; an expansion table carries ambiguities (`he's` = he is /
   he has) a completeness check does not need.
4. Numeral fold: a maximal run of number words from the pinned closed list (zero
   through ninety, hundred, thousand, million, billion, trillion) becomes one
   placeholder `<num>`; any token containing a digit becomes one `<num>`. THREE
   HUNDRED DOLLARS becomes `<num> dollars`, and `$300` becomes `300 dollars`
   becomes `<num> dollars` — the case that settles the numeral treatment. The fold
   is value-blind by design: the raw text stands beside every figure, and a wrong
   value is a hearing error the record describes, not skipped speech. Ambiguous
   forms are not folded: `and` is not a number word, so THREE HUNDRED AND FIFTY
   folds to two placeholders with a spoken `and` between, and a digit-form decode
   of it leaves `and` uncovered — a false miss the replacement procedure answers,
   never a false pass. The list is pinned; extending it is a change.

Comparison: an order-preserving Needleman-Wunsch alignment of the normalized
transcript words T and decode words D — match +1, substitution 0, gap -1 on either
side; traceback from (|T|, |D|) prefers diagonal match, then diagonal substitution,
then a transcript-side gap, then a decode-side gap, pinned so the figure is
reproducible. Each transcript word is matched (equal), substituted (aligned to a
different decode word) or uncovered (aligned to a gap). A substitution consumes a
decode word at that position — the decode spoke something there; an uncovered word
has no decode word at its position — the decode passed it by or stopped. That is
the whole distinction the floor rests on. Decode-side insertions are recorded, not
gated: extra words mid-decode are hearing errors the record describes.

Figure: `exact_matches`, `substitutions`, `uncovered`, `insertions`, and
`covered = exact_matches + substitutions`, with the identities the host test pins:
covered + uncovered = |T| and exact_matches + substitutions = covered. The
denominator is the normalized transcript word count — the currency rewrite can add
a word (`$300` → `300 dollars`), so the normalized count can exceed the corpus's
raw count (60 against 59 on the probe's third clip).

Floor: **uncovered = 0**, with the closing check beside it. Reason: the failure
mode is skipped speech — greedy decoding emits the end token mid-window and stops
cleanly (the probe's 35 s clip: 69 tokens, a clean end-token stop, 55 decode words
for 77 transcript words). Every covered word consumes a distinct decode word in
order, so a decode that stops early can never cover the tail: the zero-uncovered
floor catches exactly that, at any clip length, with no tuned constant.
Substitutions are not the failure mode: the chosen clip carries one in 72 words
(she→he), and a zero-substitution rule would reject the clip the change chose. The
discarded reading — every transcript word matched, zero unmatched, on exact
matches — fails the chosen clip at that one substitution (71 of 72 exact), and the
probe's own in-order count is stricter still, stalling at the first difference
(17 of 72): it is a diagnostic, not the acceptance figure.

Closing check: the transcript's last three normalized words equal the decode's
last three (both sides at least three words). The floor already rejects an early
stop; the closing check adds the tail guard the floor alone cannot see — a decode
that covers every transcript word and then carries extra words before the end
token passes the floor and fails the closing check. Three words, not one: a single
final word can coincide by chance.

The rule's figures on the probe's three clips (computed 2026-12-08, the facts
section's VERIFIED entry):

| clip | tokens | end token | probe in-order | covered | exact | sub | uncovered | closing | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 1221-135767-0000 | 83 | yes | 17/72 | 72/72 | 71 | 1 | 0 | true | accepted |
| 4507-16021-0047 | 69 | yes | 12/77 | 55/77 | 52 | 3 | 22 | false | rejected |
| 4077-13754-0012 | 74 | yes | 16/59 | 60/60 | 60 | 0 | 0 | true | accepted |

The 4507 clip's 22 uncovered words are the 19-word tail plus the three `to`s of
the corpus's TO DAY / TO MORROW spellings (the decode merges each pair into one
word: day→today and morrow→tomorrow, substituted twice). The rule must pass the
first clip and fail the second; it does, by these figures.

### What happens to a fixture that fails

Human clip: the committed choice stands — chosen for its clear ordinary prose
among the 83 clips of the 20–30 s band, a recorded judgment the procedure does not
re-derive. If it fails acceptance at the fixture stage, the replacement is ordered
and deterministic: search the same corpus (LibriSpeech test-clean, the md5-verified
archive) and the same 20–30 s band in lexicographic utterance-id order, run the
fp32 reference decode and the acceptance rule on each candidate, and take the
first that passes; the candidates examined and their figures are recorded in the
provenance. The band's reason: the decoder line measures a 30-second window, so
the fixture fills most of one window without exceeding it. If the band is
exhausted with no passer, stop and report a finding — never loosen the rule, never
silently widen the band. The chosen clip is 11th of the 83 in that order; the ten
before it were not decoded, because the initial choice was by prose and the rule
gates it.

Synthesized passage: the audio is an input (two calls, different bytes), so a
failure is answered by a stated text change, never a re-draw of the same text
hoping for different speech. If the fixture fails acceptance, replace the passage
with its first sentence — the pinned shorter text "It is a truth universally
acknowledged, that a single man in possession of a good fortune, must be in want
of a wife." — synthesize once as a new input (new request JSON, new sha256, new
audio), and re-apply acceptance; the transcript is the new input text, and every
derived array is re-derived and re-asserted. If that fails too, stop and report a
finding. The provenance records the failed input's figures and the replacement
with its date.

### Where the figures are recorded

The provenance voice section carries, per fixture, beside `f16_matches_fp32` and
both greedy lengths: `transcript_words`, `decode_words`, `covered_words`,
`uncovered_words`, `substitutions`, `exact_matches`, `closing_matches` (bool) and
`accepted` (bool). The record's voice-fixture sections (the dated `results/rtf.md`
subsections and the `results/conformance.md` voice section) carry the same figures
per fixture, so a reader sees the fixture was accepted complete without opening
the provenance.

The regeneration **recomputes and asserts** the figures: each is a pure function
of the committed transcript, the regenerated decode (already sha-asserted byte
for byte) and the rule's code, so recomputing them on every regeneration and
asserting them equal to the recorded figures makes a drift in the rule's
implementation stop the regeneration exactly as an array drift does, and keeps
acceptance a live claim rather than a historical one. The cost is an alignment
over fewer than a hundred words. A regeneration whose recomputed figures fail
acceptance stops naming the fixture.

### Checks made for this amendment

- The rtf-measurement delta's text-agreement requirement read divergent once the
  coverage rule existed: its normalization "(case and punctuation folded)" is a
  subset of the acceptance normalization (apostrophes, numerals, currency), so the
  record and the acceptance would describe one decode two ways. Its parenthetical
  now names the acceptance rule's shared normalization; the rest of the
  requirement and its scenario are byte-identical.
- The proposal's sentence "the reference greedy decode at fp32 that ends with the
  end token by itself", the conformance delta's carry requirement and the decision
  list's item 3 state the end-token property, which the amendment keeps and adds
  to; all three stay byte-identical and read true.
- The store sweep (`git grep` over `openspec/specs` and `openspec/changes` for the
  old requirement name and the acceptance phrases) finds the old name only in this
  change's own delta, design and tasks — all restated here; no other change cites
  it.

## How a fixture is selected — the interface

- `scripts/run_rtf_measurement.py` gains `--fixture <name>` (default: the synthetic
  root). It resolves the mel path — `golden/mel_input_f16.npy` for the default,
  `golden/voice/<name>/mel_input_f16.npy` for a voice fixture — and sets
  `WHISPER_GOLDEN_INPUT` to that path for **both** arm containers (the candidate
  reads it through `golden_path`, the baseline through its `GOLDEN`).
- `whisper-conform` reads the same set through `CONFORM_GOLDEN_DIR`
  (`golden/voice/<name>/`); `decoder-greedy` then runs the engine encoder on that
  set's mel and compares with its fp32 reference.
- A host test pins the resolved path for the default and each voice fixture, so the
  stages build one interface.

## The device stage's protocol — every requirement a voice-fixture record satisfies

A decoder-line record on a voice fixture must satisfy these existing
rtf-measurement requirements (named so the stage bodies can be cut from the list):

1. The timing protocol is ten warm-ups, five timed repetitions, min and median.
2. Decoder-line RTF is the encoder plus decoder wall clock over the 30-second
   window (batch 1, production prefix, `max_length` from config).
3. The decoder line interleaves the candidate with the CTranslate2 greedy baseline
   in one session (baseline at `config.max_length`, the forced prefix).
4. The decoder line is assessed against twice the baseline (same-session ratio).
5. The encoder and decoder are timed apart inside one rep (per-step mean, tokens
   per second, the encoder re-measure against the encoder line).
6. Every repetition records a co-tenant snapshot.
7. The measurement waits for a quiet window (co-tenants ≤ 10 % CPU, 180 s retry).
8. Every candidate call runs under a memory watchdog.
9. Watchdog budgets are set per batch (batch 1: 10 GiB RSS / 6 GiB GTT delta, 12 GiB
   cgroup, no swap).
10. A decoder-line repetition runs alone on the accelerator (ten-call warm-up each
    arm).
11. The decoder line runs autotune off (`--no-default-features`) and records its
    memory peaks; the autotune-on decoder line is listed not measured.
12. Every measurement summary names its build and attention path and carries the
    decline count (each rep its own).
13. Every summary names the LayerNorm path and carries its decline count.
14. Raw evidence is kept apart from the measured record (`results/raw/` ignored;
    `results/rtf.md` committed).
15. Every decoder-line record states each arm's generated token count.
16. Kernel launches per step are counted through the execution observer outside the
    timed reps.
17. A decoder step time names the warm conditions that produced it.

Plus the seven added requirements above. The encoder-line-only requirements (batch
16, the instrumented breakdown, the autotune pre-tune) do not apply to a batch-1
decoder-line voice run. Each device run is alone on the GPU under the crate
README's documented invocation, the build release with `--no-default-features`, the
memory probe's budgets, and a co-tenant snapshot before and after.

## The stages

`tasks.md` carries the fewest true items, grouped so each group is one landing:

- **Host-only packages** — token ids in both arms, the layout assertion and
  identity functions with their host tests, the parity ready-record fields and the
  runner's refusal, the fixture argument, the word-agreement function, the decode
  loop's observer entry point and its unit tests. No device.
- **The fixtures** — `make_golden.py`'s voice path, the provenance voice section,
  the committed fixture bytes (the human clip extracted from the verified archive;
  the synthesized audio made once), the regeneration assertions, the acceptance
  check. CPU-only generation.
- **The device stage** — the decoder line on each voice fixture under the protocol
  list, the `decoder-greedy` conformance on each set, the untimed diagnostic.
- **The record and the archive** — the dated `results/rtf.md` and
  `results/conformance.md` sections, then the archive (the last item, running the
  store gate and the commit-time checks).

Each item ends in a `Gate:` that is a host command failing on `main` today; no
number is a gate; a record item's gate names the text the record must carry.

## Discarded alternatives

- **Giving the baseline the engine's room (option ii)** — changes the arm's
  definition and restates the interleaving requirement; a project decision, not
  this change. Recorded as an open question above.
- **Committing the full golden array set per voice fixture** (encoder fp32/f16,
  frontend fp32/fp64, waveform f32) — adds ≈ 16 MiB a fixture for encoder-side
  sub-tests the decode-identity question does not need; the derived arrays are
  sha-asserted at regeneration instead.
- **Committing float32 waveforms** — ≈ 1.9 MiB a fixture against ≈ 0.5 MiB FLAC /
  0.73 MiB 16-bit WAV; the compressed/16-bit input is the default.
- **Re-synthesizing the audio at regeneration** — two calls return different bytes,
  so a fresh draw can never reproduce the committed hash; the audio is an input.
- **A new conform sub-test for voice** — `decoder-greedy` already runs the engine
  end to end against the fp32 reference and reads its dir from `CONFORM_GOLDEN_DIR`;
  pointing it at a voice set needs no new sub-test code.
- **Refusing vs stating a suppression mismatch** — chose refuse (fail-closed):
  proceeding on mismatched suppression would measure a different decode than the
  reference's, defeating the parity the lane exists to prove.
- **Keeping a disagreeing f16 fixture as an oracle** — chose replace (or stated
  exclusion): a disagreeing f16 decode is not a silent identity oracle.
- **An exact match (word for word, zero substitutions)** — rejects the chosen
  clip's one hearing error (she→he) and every honest substitution; acceptance
  guards completeness, and accuracy is the record's description. The
  zero-unmatched reading on exact matches is this alternative: a resyncing exact
  count gives 71 of 72 on the chosen clip, and the probe's in-order count stalls
  at 17 of 72 — either fails the clip the change must pass.
- **A word-error-rate threshold** — a tuned constant with no principled value;
  it conflates substitutions with deletions, so it either admits an early stop
  under the threshold or rejects honest hearing errors, and a long clip losing
  only its tail can stay under any fixed percentage. The zero-uncovered floor
  separates the two classes without a constant.
- **No coverage check (the end-token-only rule as first written)** — the 35 s
  probe clip ends cleanly on the end token after 55 of 77 words and reads as
  success; nothing else catches it, because by the time a record compares text
  with the transcript the clip is already a committed oracle.
- **Choosing only short clips** — a short clip is less likely to trigger a
  mid-window end token, but the decoder line exists to measure a near-full
  30-second window, and brevity is not a proof: a short clip can still stop
  early. The rule holds at any length.
- **Expanding number words to digit form** — a number-word parser's ambiguous
  cases (years, ordinals, a written-out `and`) force either false misses or
  silent guesses; the closed-list placeholder fold is deterministic and
  value-blind by design, with the raw text beside every figure.
- **The probe's in-order count as the acceptance figure** — it stalls at the
  first difference (17 of 72 on the chosen clip); a diagnostic, not a rule.

## Open questions

- **(project decision)** Whether a same-room baseline variant (`max_length` 888)
  is ever wanted as a separate diagnostic. Not proposed here; nothing depends on
  it. What would settle it: a restatement of the interleaving requirement's
  length-cap clause through a future change.
- ~~**(implementation, host-only)** The exact leading-token layout of the baseline's
  `sequences_ids[0]`.~~ RESOLVED 2026-12-08: the returned sequence carries the
  generated ids only — neither the prompt nor the start token leads it (the VERIFIED
  fact above, observed on the synthetic fixture with the upstream wheel of the same
  version). The runner takes it as the post-prefix ids and asserts the layout;
  nothing is stripped. The image's own build is confirmed in the device stage, where
  the first baseline run prints `sequences_ids[0][:8]`.
- **(fixture stage)** The synthesized passage's measured duration, byte count and
  sha256, and the resampled mel's sha256. What settles them: the one synthesis call
  and the CPU regeneration at the fixture stage.

## Layout-and-observer amendment checks

What this amendment restated, and what it read and left byte-identical:

- The returned-sequence layout fact is now VERIFIED by the worker's own CPU probe
  (the facts section): the returned `sequences_ids[0]` carries the generated ids
  only. The token-ids requirement's last sentence and its layout scenario are
  restated to match — the runner takes the returned sequence as the post-prefix ids,
  strips nothing, and asserts the layout (refusing a prompt-led or start-token-led
  sequence, naming the first eight ids). The scenario is renamed to what now holds.
- The diagnostic requirement and its two scenarios were read against the observer:
  "engine read-back logits" is exactly what the observer delivers, and neither
  scenario names a caller-visible logits path the observer contradicts. Both read
  true once the design states the observer, so they stay byte-identical; the
  observer's construction is carried by the design's diagnostic section and task 1.7,
  not by a new delta requirement (the diagnostic's behaviour is unchanged).
- The token-identity requirement was read: its "aligned ids" / "aligned post-prefix
  `token_ids`" wording names the post-prefix ids the returned sequence now directly
  carries, so it reads true. It is outside the two requirements this amendment
  restates and stays byte-identical; the design's operational section says "returned"
  and "nothing is stripped".
- `proposal.md` was read for a layout statement: it makes none (it states the length
  bound and the per-arm ids, both true), so it stays byte-identical.
- The conformance-harness delta and the acceptance rule are untouched.
- The store sweep (`git grep` over `openspec/specs` and `openspec/changes` for the
  removed prompt-removal and start-token-led layout wording and the old scenario
  name) prints nothing, and no sibling change cites the old scenario name or the new
  observer/assertion names.

## The fold proof

Proven in a scratch copy of `openspec/` outside the repository before handoff: the
pinned CLI's `archive decode-identity --yes` merges the deltas into copies of the
main specs; each extended spec then carries the change's requirements word for
word and nothing else moves; `greedy-decoding` is untouched. The copy is removed
after the proof. The completion records what the scratch fold printed.
