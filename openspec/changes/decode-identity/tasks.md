# Tasks: `decode-identity`

Each group is one landing. Every item ends in a `Gate:` — a host command that
fails on `main` today and passes once the item is built. No timing figure is a
gate; a record item's gate names the text the record must carry. The archive is
the last item.

## 1. Host-only packages (no device)

- [x] 1.1 The baseline records its post-prefix token ids per repetition and its
  applied suppression in the ready record (`token_ids`, `last_token_id`, `stop`;
  `suppress_tokens_len`/`_sha256`, `begin_suppress_tokens_len`/`_sha256`,
  `max_length`, the effective generated bound). The call passes the reference's
  every-step list explicitly and `suppress_blank=True`.
  Gate: `git grep -n 'token_ids' main -- crates/colcheia-whisper/scripts/rtf_baseline.py`
  and `git grep -n 'suppress_tokens_sha256' main -- crates/colcheia-whisper/scripts/rtf_baseline.py`
  (both exit 1 today).

- [x] 1.2 The candidate's decode sample carries its post-prefix `token_ids`
  (including a trailing end token when emitted), beside `generated`, `transcript`
  and `stop`; the comparison uses distinct `transcription_ids`, with that tail
  stripped.
  Gate: `git grep -n '"token_ids"' main -- crates/colcheia-whisper/src/bin/rtf.rs`
  (exit 1 today).

- [x] 1.3 Write the baseline returned-sequence layout assertion
  (`assert_baseline_layout`) and the `token_identity` pure function with host tests.
  The assertion takes the returned `sequences_ids[0]` as the post-prefix generated
  ids (nothing stripped) and refuses a sequence that begins with the prompt or with
  the start token alone, naming the first eight ids; its host test covers the
  observed generated-ids-only layout (accepted verbatim), a prompt-led sequence and
  a start-token-led sequence (both refused). `token_identity` host tests cover
  identical, mid-difference, leading-difference, unequal-length proper-prefix
  (common length, null difference, false identity), end-token-tail (matching
  transcription after stripping candidate EOS), and cap-cut cases.
  Gate: `git grep -n 'def assert_baseline_layout' main -- crates/colcheia-whisper/scripts/run_rtf_measurement.py`
  and `git grep -n 'def token_identity' main -- crates/colcheia-whisper/scripts/run_rtf_measurement.py`
  (both exit 1 today).

- [x] 1.4 The runner refuses the session on a suppression-parity mismatch (naming
  the differing list and both hashes) and states the baseline's effective length
  bound beside each arm's count.
  Gate: `git grep -n 'def require_suppression_parity' main -- crates/colcheia-whisper/scripts/run_rtf_measurement.py`
  (exit 1 today).

- [x] 1.5 The runner takes `--fixture <name>` and resolves one mel path both arms
  read through `WHISPER_GOLDEN_INPUT`; a host test pins the resolved path for the
  default and each voice fixture.
  Gate: `git grep -n -- '--fixture' main -- crates/colcheia-whisper/scripts/run_rtf_measurement.py`
  (exit 1 today).

- [x] 1.6 The shared normalization and coverage alignment live once in
  `scripts/voice_text.py` (stdlib only); the word-agreement function in
  `run_rtf_measurement.py` and the acceptance check in `make_golden.py` both import
  that one definition — never one definition written twice. The word-agreement
  function compares each arm's decoded text with the fixture transcript under it,
  with a host test; it returns a description, not a score.
  Gate: `git grep -n 'from voice_text import word_agreement' main -- crates/colcheia-whisper/scripts/run_rtf_measurement.py`
  and `git grep -n 'def normalize_words' main -- crates/colcheia-whisper/scripts/voice_text.py`
  (both exit 1 today).

- [x] 1.7 The untimed first-difference diagnostic: a distinct operation per arm
  (the baseline through `return_logits_vocab=True`, the engine through the additive
  observer `greedy_decode_observed` in `src/decoder/generate.rs`), never inside a
  timed repetition; a host test pins the separation. Build the observer entry point
  (the same loop with a per-step callback receiving the step index — the number of
  tokens generated so far — and that step's untransformed read-back logits) and the
  suppression-aware leading-candidate helper in that file; `greedy_decode` and
  `greedy_decode_with_length` keep their signatures and pass no observer. The loop's
  host-only unit tests (synthetic logits through the scoring closure, as the existing
  tests do) pin: tokens identical with and without an observer; the observer sees at
  each step the same vector the argmax saw; the helper's leading two honour the
  suppression and the tie rule.
  Gate: `git grep -n 'return_logits_vocab' main -- crates/colcheia-whisper/scripts/rtf_baseline.py`
  (exit 1 today) and
  `git grep -n 'fn greedy_decode_observed' main -- crates/colcheia-whisper/src/decoder/generate.rs`
  (exit 1 today).

## 2. The fixtures (CPU-only generation)

- [x] 2.1 `make_golden.py` gains a voice path: derive the waveform, frontend mel
  and encoder outputs from each committed audio, run the fp32 and f16 reference
  greedy decodes, assert every derived sha256, and apply the acceptance rule (fp32
  ends at the end token and covers the transcript — zero uncovered words under the
  shared alignment, the transcript's last three words end the decode; a disagreeing
  f16 decode replaced or stated-and-excluded).
  Gate: `git grep -n 'voice' main -- crates/colcheia-whisper/scripts/make_golden.py`
  (exit 1 today).

- [x] 2.2 Commit the human fixture `golden/voice/librispeech-scarlet-letter/`: the
  clip `1221-135767-0000` FLAC (md5-verified archive), `mel_input_f16.npy`,
  `decoder_greedy_fp32.npy`, `decoder_greedy_f16.npy`, `transcript.txt`, and the
  provenance voice section (source, CC BY 4.0 attribution, LibriVox public-domain
  sentence and US limit, archive md5, clip id, duration, sample rate, every sha256,
  the acceptance figures).
  Gate: `git cat-file -e main:crates/colcheia-whisper/golden/voice/librispeech-scarlet-letter/mel_input_f16.npy`
  (fails today).

- [x] 2.3 Make the synthesized audio once (the fixed Pride and Prejudice text,
  voice `af_heart`, speed 1.0), commit `golden/voice/kokoro-pride-and-prejudice/`
  (the returned WAV, `mel_input_f16.npy`, both greedy-id arrays, `transcript.txt`)
  and its provenance (model and Apache-2.0, service image digest, voice, speed,
  request JSON sha256, audio sha256, resample method and version, the acceptance
  figures).
  Gate: `git cat-file -e main:crates/colcheia-whisper/golden/voice/kokoro-pride-and-prejudice/mel_input_f16.npy`
  (fails today).

- [x] 2.4 The regeneration asserts every voice hash and the recorded coverage
  figures, recomputing them from the regenerated decode, and stops on drift; the
  synthetic set's arrays and provenance stay byte-identical; a host test pins the
  stop on an altered hash.
  Gate: `git grep -n '"voice"' main -- crates/colcheia-whisper/golden/PROVENANCE.json`
  (exit 1 today).

## 3. The device stage (alone on the GPU, autotune off, the documented invocation)

- [ ] 3.1 Run the decoder line on each voice fixture under the design's protocol
  list (ten warm-ups, five interleaved timed reps, the quiet window, the snapshots,
  the watchdogs, the decline counts, the launch accounting); the dated
  `results/rtf.md` subsections carry each arm's generated counts and token ids, the
  token identity, the text agreement, the stated length bound and the untimed
  first-difference diagnostic.
  Gate: `git grep -n 'voice fixture' main -- crates/colcheia-whisper/results/rtf.md`
  (exit 1 today; the record text the item must carry).

- [ ] 3.2 Run `whisper-conform decoder-greedy` against each voice set through
  `CONFORM_GOLDEN_DIR`; the `results/conformance.md` voice section reports
  `generated_len`, `reference_len`, `first_difference` and `stop` per fixture.
  Gate: `git grep -n 'voice' main -- crates/colcheia-whisper/results/conformance.md`
  (exit 1 today).

## 4. The record and the archive

- [ ] 4.1 The record states, per voice fixture, whether the two implementations
  agree token for token on natural speech, with the identical leading count, the
  first difference if any, each arm's stop reason, the text agreement under the
  shared normalization and the fixture's acceptance figures; the synthetic
  fixture's sections are unchanged.
  Gate: `git grep -n 'agree token for token' main -- crates/colcheia-whisper/results/rtf.md`
  (exit 1 today).

- [ ] 4.2 Archive the change through the CLI and run the store gate and the
  commit-time checks: `bash scripts/openspec-validate.sh` prints `openspec: OK`,
  `uvx --from pre-commit pre-commit run --all-files` passes, then
  `npx -y @fission-ai/openspec@2.2.0 archive decode-identity --yes` and
  `openspec validate --specs --strict`.
  Gate: `bash scripts/openspec-validate.sh` (the store gate) and
  `git ls-tree main openspec/changes/archive/ | grep decode-identity`
  (the archive does not exist on `main` today).
