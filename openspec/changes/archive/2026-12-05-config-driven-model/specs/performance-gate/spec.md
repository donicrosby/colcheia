## MODIFIED Requirements

### Requirement: GEMM gate measures the three encoder shapes one GEMM at a time

The GEMM gate SHALL time C = A × B in bf16 on the three encoder shapes read
from the configuration record — projection, MLP up and MLP down — each alone
and never stacked inside an encoder layer.

#### Scenario: Twelve cells at the original pins
- **WHEN** the gate runs over the three shapes at batch 1, 4, 8 and 16
- **THEN** the shapes are projection (K = config.d_model 1280, N = 1280), MLP up (K = 1280, N = config.encoder_ffn_dim 5120) and MLP down (K = 5120, N = 1280), with M = batch × config.max_source_positions 1500, each cell counted as 2 × M × K × N operations (4.915 GFLOPs for the projection shape at batch 1, 314.573 GFLOPs for each MLP shape at batch 16), batches 4 and 16 gated
- Proved by: the GEMM parity spike's record, measured 2026-11-27 on the Strix Halo gfx1151 (baseline torch 2.10.0+rocm7.13.0a20260513 on HIP 7.13.26183; candidate cubecl 0.11.4, cubek 0.3.1, Rust 1.98.1): twelve rows, one per shape × batch, each cell's operations counted as 2 × M × K × N by its harness

#### Scenario: Six gated cells at the bumped pins
- **WHEN** the gate was re-run at the bumped pins
- **THEN** the three shapes were timed at batch 4 and batch 16 for the verdict, and batch 1 and 8 were recorded without being gated
- Proved by: the pin-bump spike's record, measured 2026-12-01 on the same box and image at the bumped pins: its perf gate table times the three shapes at batch 4 and 16, and its not-measured note records batch 1 and 8 as recorded but ungated

### Requirement: Kernel comparisons outside the gate always run and record ratios only

Attention, conv1d, STFT and decode-shaped GEMM SHALL be compared with their
torch or MIOpen baselines whether or not the gate opens, recording ratios with
no threshold, and the verdict SHALL carry one line per kernel type. The gate's
timing and repetition discipline SHALL apply.

#### Scenario: Stem conv1d cases and decode shapes
- **WHEN** conv1d and decode-shaped GEMM are compared
- **THEN** conv1d covers the two stem cases (config.num_mel_bins → config.d_model, kernel 3, stride 1; config.d_model → config.d_model, kernel 3, stride 2), and the forty decode-shaped GEMM cells use M = tokens per sequence × batch over the four decoder shapes
- Proved by: the kernel-comparison spike's record (measured 2026-11-27 on the same box): the two stem conv1d cases at batch 8 and the forty decode-shaped GEMM cells over the four decoder shapes

#### Scenario: Four kernel types recorded at the original pins
- **WHEN** the kernel comparisons ran at the original pins
- **THEN** attention, conv1d, STFT and decode-shaped GEMM each recorded ratios with no threshold, and the verdict carried one line per type
- Proved by: the consolidated perf-gate verdict and the kernel-comparison spike's record (2026-11-27): attention, conv1d, STFT and decode-shaped GEMM each recorded a median ratio with no threshold — 0.80, 0.02, 0.89 and 0.73 — and the verdict carried one line per type

#### Scenario: Forty decode-shaped cells
- **WHEN** the decode-shaped GEMMs ran
- **THEN** forty cells covered tokens per sequence {1, 2, 4, 8, 16} × batch {1, 4} over the four decoder shapes
- Proved by: the kernel-comparison spike's record (measured 2026-11-27), its forty-row GEMM table: tokens per sequence {1, 2, 4, 8, 16} × batch {1, 4} over the four decoder shapes

### Requirement: Attention comparison records both strategies and takes the faster median

The attention comparison SHALL benchmark the `Unit` and the
`BlackboxAccelerated` strategies as separate variants on Q, K and V of shape
(batch, config.encoder_attention_heads, config.max_source_positions,
config.d_model / config.encoder_attention_heads) in bf16 without a mask, at
batch 4 and batch 16. The faster median SHALL be the candidate line; both
variants, the attention autotune key and the device plane size SHALL be
recorded, an unavailable variant with its error.

#### Scenario: One strategy launchable
- **WHEN** attention was compared at batch 4 and batch 16
- **THEN** `Unit` ran at 0.809 and 0.785 of torch SDPA, `BlackboxAccelerated` was recorded as unavailable with its error, and the plane size was 32
- Proved by: the kernel-comparison spike's record (measured 2026-11-27), its strategy-variant tables: `Unit` ran at 0.809 of torch SDPA at batch 4 and 0.785 at batch 16, `BlackboxAccelerated` was recorded as unavailable with its error ("Stage seq_q must divide problem seq_q"), the attention autotune key was recorded, and the device plane size was 32

### Requirement: Encoder-line baseline is the CTranslate2 encoder-only forward

The encoder-line baseline SHALL be `WhisperModel.encode` from
faster-whisper on CTranslate2 with `compute_type="float16"`, fed one
unbatched mel of shape determined by the configuration record.

#### Scenario: Baseline input contract enforced
- **WHEN** the baseline service receives its mel
- **THEN** it refuses any array that is not `(128, 3000)` and passes it to `encode()` unbatched
- Proved by: `crates/colcheia-whisper/scripts/rtf_baseline.py` (`encode input must be (128, 3000)`)

#### Scenario: Encoder-only window
- **WHEN** the baseline was timed
- **THEN** the window was the `encode()` call and its return on an already prepared mel
- Proved by: `crates/colcheia-whisper/scripts/rtf_baseline.py` (the `measure` operation); `crates/colcheia-whisper/results/rtf.md`, "Protocol"

### Requirement: Encoder-line candidate is the checkpoint-built Burn encoder timed by a synchronised forward

The encoder-line candidate SHALL be the Burn `WhisperEncoder` at the pinned
revisions in F16, the checkpoint's dtype, with the trained positional
embedding loaded from the checkpoint and never recomputed.

#### Scenario: Positional embedding from the checkpoint
- **WHEN** the encoder is built and its weights loaded
- **THEN** `embed_positions.weight` is the checkpoint tensor, and a renamed source key breaks the key proof
- Proved by: `crates/colcheia-whisper/src/encoder.rs` (`EmbedPositions`) and `crates/colcheia-whisper/tests/checkpoint.rs`

#### Scenario: Forward timed between syncs
- **WHEN** the candidate measured one forward
- **THEN** it synced, read the clock around the forward, synced again, and reported min and median over five repetitions
- Proved by: `crates/colcheia-whisper/src/bin/rtf.rs` (the `measure` operation); `crates/colcheia-whisper/results/rtf.md`, "Protocol"
