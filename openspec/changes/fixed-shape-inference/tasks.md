# Tasks

- [x] Add host-side full-window waveform preparation, preserve original chunk
  metadata, skip empty windows and refuse an oversized unsplit chunk before
  upload. Gate: host tests cover one sample, a short window, exactly the
  configured maximum, an oversized window and no speech; existing
  frontend-short and long-form composition tests retain their assertions.
- [ ] Add checkpoint-derived decoder bucket selection, fixed-size indexed
  cache writes and reads, and masking of every unfilled position; reset all
  per-window state. Gate: host tests exercise every length and transition,
  arbitrary tail values, EOS, prompt-inclusive length caps and slot reuse;
  compare with the old decoder under the existing numeric rule.
- [ ] Score detector rows at one fixed device extent while carrying context
  and recurrent state and collecting probabilities on the host. Gate: the
  detector golden and windowing tests cover multi-row, partial final row,
  empty input and consecutive recordings; values and chunk boundaries meet
  their existing oracle rules.
- [ ] Warm the complete served path, including detector, cross-cache creation
  and reuse, all decoder position buckets through the target cap, logits
  readback, synchronization and state reset. Gate: startup tests observe each
  bucket once, prove forced continuation cannot stop on EOS, count the
  metadata-only bucket completion records and inject a typed failure at each
  stage.
- [ ] Integrate startup with probes: bind after accepted configuration, keep
  readiness at 503 `starting` and transcription at 503 with `Retry-After`
  throughout the blocking load and warm-up, set ready only on success, and
  preserve the listener-only contract. Gate: probe tests demonstrate live
  responses during a stalled warm-up, a successful transition and a failed
  startup exit. Reconcile the older `engine-executor` bind-order and
  no-compilation claims with the `probes` contract before their spec fold.
- [ ] Run existing frontend, decoder, detector and long-form conformance on
  the target device, including each decoder boundary and adversarial unused
  cache values; record all oracle differences without widening tolerances.
  Gate: every existing numeric and long-form parity check passes.
- [ ] Inventory compile events with a cold-process positive control and
  operation/shape/dtype identifiers; exercise the entire warm-up and unseen
  legal request lengths, all decoder transitions and request-dependent
  branches. Gate: every admitted post-warm-up request has zero compile events;
  any backend without observable events is recorded as not measured.
- [ ] Measure cold and warm complete startup, first versus repeated requests,
  and detector plus end-to-end cost against a same-session baseline on the
  shared device. Gate: one warm-up and at least five measured repetitions,
  minimum and median, existing performance and numeric rules, and co-tenant
  evidence are recorded; no unmeasured time is invented.
- [ ] Run `bash scripts/openspec-validate.sh` and the repository's
  `pre-commit run --all-files` checks. Gate: `openspec: OK` and all checks
  pass.
