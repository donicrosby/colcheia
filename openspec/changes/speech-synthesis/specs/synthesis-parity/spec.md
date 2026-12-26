## Purpose

The parity oracle for the ported synthesizer: teacher-forced logit agreement
against the pinned reference implementation per family and size, free-running
perceptual checks — round-trip intelligibility through this repository's own
Whisper and speaker similarity for clones and presets — the sampling
conditions recorded with every figure, and the reference run only in a
one-off container on the device host.

## ADDED Requirements

### Requirement: Teacher-forced logit parity

For every served family and size, the engine SHALL agree with the pinned
reference implementation's logits under teacher forcing on identical
prefixes — the talker's codebook-0 logits and the code predictor's
per-codebook logits — in fp32, within a threshold set from the first
measurement the way the Whisper parity thresholds were set. The comparison
SHALL run on the device host, in a one-off container, alone on the
accelerator.

#### Scenario: The parity record carries the derivation

- **WHEN** a family's parity run completes
- **THEN** the record names the family, size, prefix set, the measured
  agreement, the threshold and how the first measurement set it — proved by
  the parity record under the crate's results directory

#### Scenario: A family gates on its own parity

- **WHEN** a family's parity run has not passed
- **THEN** that family is not served — proved by the parity record's verdict
  line per family and size

### Requirement: Perceptual parity

Free-running engine audio SHALL pass two perceptual checks against the
reference's output for the same inputs and seed conditions: round-trip word
error rate — the engine's audio transcribed by this repository's own Whisper
against the fixture texts, within a bound recorded from the reference's own
round trip — and speaker similarity for clones and presets, the cosine
distance between x-vectors the reference's speaker encoder extracts from the
reference's and the engine's audio.

#### Scenario: The perceptual record is complete per family

- **WHEN** a family's perceptual run completes
- **THEN** the record holds the word error rate and, for clones and presets,
  the similarity figure, each beside the reference's own figure from the same
  session — proved by the parity record

### Requirement: Recorded sampling conditions

Every parity and perceptual figure SHALL name the conditions that produced
it: temperature, top-k, top-p, repetition penalty, seed, precision and
runtime; a runtime not measured SHALL be recorded as not measured, never
excluded.

#### Scenario: No naked figure

- **WHEN** the parity record is read
- **THEN** every figure carries its conditions — proved by the parity
  record's condition columns

### Requirement: Pinned reference oracle

The oracle SHALL be the `qwen-tts` package at a pinned release, run in a
one-off container on the device host — never inside a live service container
and never on a billable resource — and the pin SHALL be named in the parity
record beside every comparison it produced.

#### Scenario: The oracle run is reproducible from the record

- **WHEN** the parity evidence is read
- **THEN** it names the package release, the container invocation and the
  checkpoint revisions used — proved by the parity record's evidence section
