# Tasks

Long-form transcription is unbuilt; every box is open. Tasks run in order,
each gated on the one before it; each task is one independently verifiable
unit of work. Each group's
heading names where its work runs. Every item ends in a `Gate:` — a host
command that fails on `main` today and passes once the item is built; run it
at your tip with `HEAD` in `main`'s place. Every gate command below exists at
the engine commit this change is written on unless the item says an earlier
task creates it. No timing figure is a gate; a record item's gate names the
text the record must carry. A device run is never a gate.

Each task clears the `(planned; not built)` markers of the proofs it builds,
in its own commit — a proof line is a claim the task that builds it settles.
The close-out gates on no marker remaining under `openspec/specs` or
`openspec/changes`.

Generator tasks run in bounded processor-only containers: `--rm`,
`--network none`, no `--device`, no GPU group, a memory limit with no swap,
one container at a time, the repository read-only, outputs written by the
container itself. Weights files are operator-supplied at run time and never
committed; a golden's provenance names each file's sha256. Every new
fixture's bytes are measured when generated, never named before.

## The detector crate — host, no device

- [x] Create `crates/colcheia-voice-activity` as a workspace member in the
  root `Cargo.toml`: the ported network (the release operation list — the
  spectral convolution, the magnitude step, the four convolutions with their
  activations, the recurrent cell with carried state, the projection), the
  per-file framing configuration (context samples, new samples, reflect pad
  amount and side, cell-row order), and the loader for both files (the
  release safetensors; the baseline ONNX initializers with the fused-bias
  split), with the bidirectional key-equality proof header-only before any
  tensor loads. The crate names no transcription model and depends on no
  model's crate; the portable CPU path is the default, the accelerator
  backend behind a feature. Host unit tests on synthetic weights: the
  operation order and shapes, the streaming context and state carry, the
  reset on a new recording, the partial-last-frame pad, both key proofs (a
  missing or renamed key refused), the default file choice. Gate:
  `git cat-file -e main:crates/colcheia-voice-activity/Cargo.toml` (exit 128
  today) and `git grep -n 'colcheia-voice-activity' main -- Cargo.toml`
  (exit 1 today). `cargo test -p colcheia-voice-activity` (the package this
  task creates) passes in the pinned build image;
  `cargo tree -p colcheia-voice-activity` lists no model's crate.

## Detector goldens — processor-only containers in the two oracle images

- [x] Add `crates/colcheia-voice-activity/scripts/generate_golden.py`: on the
  committed human-clip input (a copy of the transcription crate's committed
  fixture audio, its sha256 asserted equal) and a constructed seeded
  silence-and-tone waveform, regenerate the release export's per-frame
  probability dump in the pinned reference image (the tag's TorchScript
  route, CPU) and the installed detector's dump in the baseline image (CPU,
  threads 1/1); commit the dumps, the inputs and the provenance (image
  digests, library versions, weights sha256s, input sha256s, per-array
  sha256s, the device `cpu`). Measure every committed byte at generation.
  The weights files are mounted read-only at run time, never committed.
  Gate: `git cat-file -e main:crates/colcheia-voice-activity/scripts/generate_golden.py`
  (exit 128 today) and `git cat-file -e main:crates/colcheia-voice-activity/golden/PROVENANCE.json`
  (exit 128 today).

- [x] Prove the port's numerics on the processor path against each file's
  oracle: host golden tests consuming the committed dumps with the weights
  supplied at run time (skipped and documented when absent, as the
  checkpoint-dependent tests are), the maximum absolute difference at most
  1e-5 with no NaN or Inf, the actual differences recorded. Settle the
  baseline file's framing by running the candidate framings against the
  installed detector's dump and record the matched framing in the golden's
  provenance; if none matches, stop and return the finding to the design
  with its measured differences — never widen the rule. Clears the numeric
  and framing proof markers of the voice-activity-detection delta. Gate:
  `git grep -n 'release_file_matches_export_probabilities' main -- crates/colcheia-voice-activity`
  (exit 1 today) and `cargo test -p colcheia-voice-activity` (created by the
  first task) passes at the tip with the weights supplied.

## The windowing crate — host, no device

- [x] Create `crates/colcheia-speech-windowing` as a workspace member:
  std-only, no tensor library, no model named; the boundary machine (the
  library's ordered rules with every option an explicit input — threshold,
  negative-threshold rule, no minimum speech, 2000 ms minimum silence,
  400 ms pad, the legacy maximum-speech cut with its 98 ms prev_end
  tracking, the full-extra-frame input padding, the pad pass, the tail
  rule), the chunk collector (whole chunks joined to a caller maximum,
  default thirty seconds; an oversized chunk unsplit in its own window; the
  no-speech empty window; the offset/duration/segments metadata), and the
  silence map (cumulative dropped silence, bisect resolution, the
  boundary-exact end rule, two-decimal rounding). Per-rule host tests with
  hand-computed probability sequences cover every ordered rule and both
  legacy-cut branches. Gate:
  `git cat-file -e main:crates/colcheia-speech-windowing/Cargo.toml`
  (exit 128 today) and `git grep -n 'colcheia-speech-windowing' main -- Cargo.toml`
  (exit 1 today). `cargo test -p colcheia-speech-windowing` (the package this
  task creates) passes; `cargo tree -p colcheia-speech-windowing` lists no
  tensor library.

## Windowing goldens — processor-only container in the baseline image

- [x] Add `crates/colcheia-speech-windowing/scripts/generate_golden.py`: in
  the baseline image run the installed `get_speech_timestamps`,
  `collect_chunks` and `restore_speech_timestamps` on the named inputs — the
  three committed voice fixture audios and constructed inputs (the committed
  clip concatenated with silence gaps into a multi-window recording, a
  maximum-speech cut, a pad merge across a short gap, the no-speech case),
  all regenerable from committed bytes or seeded — and commit the
  probability dumps, chunk lists, window metadata and restored times with
  provenance (image digest, library versions, input sha256s). Host golden
  tests compare the crate's three stages against the committed outputs,
  including a boundary-exact end time. The chunk lists committed for the
  three voice fixture audios are the cut the voice-fixture timestamped
  goldens consume to build their per-window references; that task runs after
  this one. Measure every committed byte at
  generation. Clears the windowing golden proof markers. Gate:
  `git cat-file -e main:crates/colcheia-speech-windowing/scripts/generate_golden.py`
  (exit 128 today) and `git grep -n 'chunks_match_installed_library' main -- crates/colcheia-speech-windowing`
  (exit 1 today).

## Timestamped decode and frontend padding — host, no device

- [x] Add the timestamped greedy loop to the transcription crate as additive
  entry points (`greedy_decode_timestamped` beside the production entries,
  whose signatures and behaviour are unchanged): the three-token prefix
  helper on the generation record, the six timestamp rules applied on the
  host to the read-back logits after the suppression lists (one readback per
  step kept, the lowest-id tie-break kept), the segment builder (consecutive
  pairs, the single-trailing-timestamp ending, the no-pair whole-window
  segment, float64 window-relative times, text through the committed
  tokenizer). The generation record parse gains `max_initial_timestamp_index`
  from the checkpoint's file. Host tests per rule with a stubbed scorer, the
  prefix resolution, the 448-position cap arithmetic, and the pairing cases.
  Clears the greedy-decoding delta's proof markers. Gate:
  `git grep -n 'greedy_decode_timestamped' main -- crates/colcheia-whisper/src`
  (exit 1 today) and `git grep -n 'max_initial_timestamp_index' main -- crates/colcheia-whisper/src/config.rs`
  (exit 1 today); `cargo test -p colcheia-whisper --lib` passes at the tip.

- [x] Pad the frontend's short audio: the preprocessor record parse gains
  `n_samples`; `log_mel_f32` zero-pads audio shorter than `n_samples` on the
  right before the STFT and rejects longer audio with an error naming the
  bound. Host tests: a 96 000-sample constructed waveform yields
  (1, 128, 3000) with the padding region at the content-tracking silence
  floor; the committed 480 000-sample waveform's output is byte-identical to
  the unpadded pipeline's; an over-long waveform is refused before any STFT.
  Clears the whisper-frontend delta's proof markers. Gate:
  `git grep -n 'n_samples' main -- crates/colcheia-whisper/src/config.rs`
  (exit 1 today); `cargo test -p colcheia-whisper --lib` passes at the tip.

## Long-form composition — host, no device

- [x] Add the long-form entry point (`transcribe_long_form`) to the
  transcription crate, consuming the two new crates: explicit options (the
  boundary machine's, the window maximum, the decode length) with the
  library's defaults; detector over the recording, windows from the
  collector, each window decoded alone at batch one with the timestamped
  loop from its own prefix, segment times restored through the silence map
  of the chunks its window was built from, segments returned in recording
  order. Host composition tests with a stubbed detector and decoder: the
  windows fed, the restored times, the recording order, the independent
  prompts, an option override reaching the machine, a short window padded.
  Clears the long-form-transcription delta's host proof markers. Gate:
  `git grep -n 'transcribe_long_form' main -- crates/colcheia-whisper/src`
  (exit 1 today); `cargo test -p colcheia-whisper --lib` passes at the tip.

## Voice-fixture timestamped goldens — processor-only containers in the reference and baseline images

- [x] Extend the voice path of `crates/colcheia-whisper/scripts/make_golden.py`
  and `scripts/golden_voice.py`: for each of the three voice fixture sets run
  the reference's timestamped greedy decode at fp32 (`return_timestamps=True`,
  `language="en"`, `task="transcribe"`, `do_sample=False`, `num_beams=1`,
  `return_dict_in_generate=True`) on the set's whole committed audio and
  commit `decoder_timestamped_fp32.npy` (the post-prefix generated ids
  including the end token when emitted) and `decoder_timestamped_segments.json`
  (the reference's paired segments: start, end, text, tokens) — the oracle of
  the decoder-timestamped sub-test alone. Then build the per-window references
  the long-form comparison reads: read the chunk lists and window metadata the
  windowing goldens committed for that fixture audio (that task runs before
  this one), cut each window's samples from the committed fixture audio by its
  chunk boundaries (the concatenation of `audio[start:end]` over the window's
  chunks, the collector's own cut), and run the same timestamped greedy decode
  on each window's samples — the reference's waveform padding to `n_samples`
  applies as it does to the whole fixture. Commit
  `decoder_timestamped_windows.json` (per window, in order: the cut's chunk
  sample bounds, the post-prefix ids including the end token when emitted, the
  stop reason, and the paired segments with window-relative start, end, text
  and tokens). In the baseline image, apply the installed library's
  `restore_speech_timestamps` to those window-level segments over the window's
  chunks and commit `decoder_timestamped_windows_restored.json` (per window,
  the expected recording-time segments). A fixture whose windows are not the
  whole fixture is the normal case, not an exception; the human clip's single
  window is a proper cut of its audio (the design carries the measured cut).
  For the window set also commit `waveform_f32.npy`, `frontend_logmel_fp32.npy`
  and `frontend_logmel_fp64.npy` derived from its committed audio. Extend the
  provenance (per-file sha256s, the timestamped prompt, each set's and each
  window's stop reason, both image digests and library versions, the sha256 of
  the chunk list each window was cut by) and the inventory and hash tables in
  `scripts/tests/test_golden_voice.py`. The timestamped references are recorded
  as the reference's own output, not re-accepted under the no-timestamps
  coverage rule. The number of windows each of the other two fixtures yields,
  and whether a window equals its whole fixture, is ASSUMED until the windowing
  goldens commit their chunk lists; that task settles it. Measure every
  committed byte at generation. The scripts suite is this task's gate twice:
  `python3 -B -m unittest discover -s crates/colcheia-whisper/scripts/tests`
  on `main` before the build (if it does not pass there, report that first)
  and at the tip, run in the sandbox where `docker` is on the PATH. Clears
  the conformance-harness delta's fixture proof markers. Gate:
  `git grep -n 'decoder_timestamped_fp32' main -- crates/colcheia-whisper/scripts`
  (exit 1 today), `git grep -n 'decoder_timestamped_windows' main -- crates/colcheia-whisper/scripts`
  (exit 1 today) and the suite reads OK at the tip.

## Conformance sub-tests — host wiring, no device

- [x] Wire `decoder-timestamped` and `frontend-short` into
  `crates/colcheia-whisper/src/bin/conform.rs`: the timestamped sub-test runs
  the timestamped loop on the set's `mel_input_f16.npy` and compares
  post-prefix tokens with `decoder_timestamped_fp32.npy` and paired segments
  with `decoder_timestamped_segments.json` (lengths, first difference, stop
  reason, segment comparison reported); the short-frontend sub-test reads
  the window set's waveform and frontend arrays, runs the padded frontend on
  the short waveform and compares all 3000 frames under the frontend rule,
  reporting the padding region's maximum absolute difference. Both join
  their inputs through `golden_dir()` only; the provenance guard resolves
  from the golden root for the voice sets (they carry no provenance file).
  Host argument-parsing tests; run each entry point once with no device to
  see the guard or usage print before any device opens. Gate:
  `git grep -n 'decoder-timestamped' main -- crates/colcheia-whisper/src/bin/conform.rs`
  (exit 1 today) and `git grep -n 'frontend-short' main -- crates/colcheia-whisper/src/bin/conform.rs`
  (exit 1 today).

- [x] Re-derive the frontend rule's line from measurement: one rule for the
  thirty-second and the short sub-tests — the candidate's P50 at most 2.5×
  the baseline's and at most 1e-5 — with the derivation beside it in the
  store and in the record, produced by a committed script. The rule's two
  limits are named once and both sub-tests call one function; three unit
  tests pin the two admitted pairs and the two refusals; the derivation
  script reproduces both runs' figures and its tests run on hand-worked
  arrays; the record's dated section carries the derivation. Gate:
  `git grep -n -E 'const FRONTEND_(RATIO|CANDIDATE)_LIMIT: f64' HEAD -- crates/colcheia-whisper/src/bin/conform.rs`
  prints two lines; `git grep -c -F 'candidate_p50_limit' HEAD -- crates/colcheia-whisper/src/bin/conform.rs`
  prints a count of at least 2; `git ls-files crates/colcheia-whisper/scripts/frontend_rule_derivation.py`
  prints the path; the three named tests pass; the derivation script's two
  runs print the measured figures; `bash scripts/openspec-validate.sh` prints
  `openspec: OK`.

## Device conformance — DEVICE; waits for the witnessed window

- [x] Run the device conformance: the detector's device proof against both
  oracle dumps, `decoder-timestamped` against each of the three voice fixture
  sets, `frontend-short` on the window set, and the long-form entry point on
  each voice fixture's audio. This task touches the device: its first run of
  the new code waits for a witnessed window, and each run's blast radius —
  what a fault in it takes down, the host included — is written down before
  the run. Each run alone on the
  GPU, autotune off (`--no-default-features`), under the memory probe, in the
  crate README's documented invocation; the co-tenant state recorded with
  every run. Append a dated section to
  `crates/colcheia-whisper/results/conformance.md` (appended, never written
  over an earlier section) carrying each sub-test's summary, the detector's
  measured differences, the padding-region difference, the long-form
  per-window token identity against `decoder_timestamped_windows.json` and
  its restored recording-time segments against
  `decoder_timestamped_windows_restored.json` (window by window, concatenated
  in recording order for a multi-window fixture), and the deviations. The
  detector's runs are judged by the voice-activity delta's numeric rule: a
  maximum absolute difference of at most 1e-4 with no NaN or Inf against each
  weights file's own oracle dump. No
  timing figure is taken. Clears the device proof markers of every delta.
  Gate (the record's text, not a run):
  `git grep -n 'Timestamped decode conformance' main -- crates/colcheia-whisper/results/conformance.md`
  (exit 1 today), and the same grep for the detector, short-frontend and
  long-form section headings the record carries.

## Close-out — host

- [ ] Sweep the proof markers, validate, run the commit-time checks and
  archive. Every preceding task clears its own markers; this task verifies
  none remains, runs the store gate and the commit-time checks, archives the
  change through the CLI (`npx -y @fission-ai/openspec@2.2.0 archive
  vad-chunked-long-form-transcription --yes`), and re-runs the store gate on
  the archived store. Gate:
  `git grep -c -F 'planned; not built' main -- openspec/specs openspec/changes`
  prints nothing after the archive; `scripts/openspec-validate.sh` prints
  `openspec: OK`; `uvx --from pre-commit pre-commit run --all-files` passes.
