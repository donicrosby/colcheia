## Purpose

The timing record for speech synthesis on the device host: time to first
packet, real-time factor per family and size, and concurrent streams under
batched decode, each measured against the reference implementation in the
same session on the same accelerator under the repository's benchmark
discipline — five repetitions after a warm-up, min and median reported,
co-tenant state in evidence only.

## ADDED Requirements

### Requirement: Time to first packet

The engine SHALL report time to first packet for every served family and
size in streaming mode, measured on the device host inside the ROCm
container, five repetitions after one warm-up, min and median recorded,
against the reference implementation measured in the same session on the
same accelerator.

#### Scenario: The record holds the figure with its baseline

- **WHEN** a family's timing run completes
- **THEN** the results record holds min and median time to first packet
  beside the reference's same-session figure and the ratio — proved by the
  measurement record under the crate's results directory

### Requirement: Real-time factor per family and size

The engine SHALL report the real-time factor — generation wall time over
audio duration — for every served family and size in non-streaming mode,
under the same protocol and same-session baseline as the first-packet
measurement.

#### Scenario: The record holds the factor per family

- **WHEN** the timing runs complete
- **THEN** the results record holds min and median real-time factor per
  family and size beside the same-session reference ratio — proved by the
  measurement record

### Requirement: Concurrent stream timing

The engine SHALL report time to first packet and real-time factor for
concurrent synthesis streams under the batched decode at the concurrency
levels the measurement names, with the batch cap recorded beside the
figures; a concurrency not measured is recorded as not measured.

#### Scenario: Concurrency figures carry the batch conditions

- **WHEN** a concurrency timing run completes
- **THEN** the record holds per-stream min and median figures at each
  measured concurrency with the batch cap and composition behaviour named —
  proved by the measurement record

### Requirement: Reference-encode skip saving

When the `stored-voices` feature is enabled, time to first packet SHALL
be measured for the same reference served once inline and once through a
stored voice, under the same protocol: five repetitions after one
warm-up, min and median of each path recorded, and the saving (the
reference encode time) named beside the figures.

#### Scenario: The record names the saving

- **WHEN** the stored-voice timing runs complete
- **THEN** the figures show the inline and stored first-packet latencies
  and their difference — proved by the measurement record under the
  crate's results directory

### Requirement: MP3 encode cost

When the `mp3` feature is enabled, the elapsed time to encode the
synthesized audio SHALL be measured per response under the same protocol:
five repetitions after one warm-up, min and median recorded. The encode
time SHALL be carried in the timing record beside the first-packet
latency and RTF figures, and SHALL be shown to complete within the write
deadline.

#### Scenario: Encode time is recorded

- **WHEN** the MP3 timing runs complete
- **THEN** the timing record carries the median encode time per-second
  and total — proved by the measurement record under the crate's results
  directory

### Requirement: Measurement conditions and evidence

Every synthesis timing figure SHALL name what produced it — the family and
size, precision, runtime, batch, protocol and the same-session baseline —
and co-tenant and device state SHALL stay in the run's evidence, never in a
committed document; raw captures are regenerable and never committed.

#### Scenario: The record is readable alone

- **WHEN** the results record is read without its evidence
- **THEN** every figure carries the conditions a reader needs, and no date,
  digest or co-tenant state appears in it — proved by the measurement record
  and the repository's file-hygiene gate
