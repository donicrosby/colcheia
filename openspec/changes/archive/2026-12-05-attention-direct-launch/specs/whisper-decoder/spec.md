## ADDED Requirements

### Requirement: The decoder attention launches the routine over the filled window and declines to the fallback

The decoder's attention call SHALL launch cubek's fused routine through the
selection's rule plan, its counts tensor built from the key and value tensors'
own sequence dimension — the filled window — so the routine reads no unfilled
slot. When the inputs, the selection or the launch decline, the call SHALL run
burn's attention for that call and count the decline; a decline SHALL NOT
panic.

#### Scenario: The counts are the filled window
- **WHEN** a one-position incremental step runs at cache length `len`
- **THEN** the counts tensor holds `len + 1`, read from the narrowed key and value tensors' own sequence dimension, and the routine attends exactly the filled window
- Proved by: code reading of `crates/colcheia-whisper/src/attention_direct.rs` and `src/decoder/cache.rs` (`write_self` narrows to `[0, len + 1)`); the poison protocol under the routine (`whisper-conform decoder-cache-identity`, planned re-run)

#### Scenario: A decline runs the fallback for that call
- **WHEN** the attempt declines, forced by construction in the host test
- **THEN** burn's attention produces the call's output, the process-wide count increments by one, and the forward returns without panicking
- Proved by: the host tests in `crates/colcheia-whisper/tests/attention_direct.rs` (planned)

#### Scenario: The cache controls hold under the routine
- **WHEN** `whisper-conform decoder-cache-identity` runs on the direct-launch build
- **THEN** poison invariance and the one-position first step stay bitwise
- Proved by: `whisper-conform decoder-cache-identity` (record: `crates/colcheia-whisper/results/conformance.md`; planned re-run)

### Requirement: The direct launch keeps the landed decoder numerics and widens no tolerance

Under the direct launch the transcript identity (444 generated tokens, the
record's sha256), the poison protocol, the one-position bitwise control and the
batched-against-incremental bound SHALL hold as landed. A bound that fails
SHALL be recorded with its per-layer trace and left standing; this change
SHALL NOT widen any tolerance, and a restatement SHALL ride a later change.

#### Scenario: Transcript identity under the routine
- **WHEN** `whisper-conform decoder-greedy` runs on the direct-launch build
- **THEN** the 444 generated tokens equal the reference and the transcript's sha256 equals `4b669c25e6122bc7c3f2d03937a6a35f295999f7d49e4af8761ccbe19811b377`
- Proved by: `whisper-conform decoder-greedy` (record: `crates/colcheia-whisper/results/conformance.md`; planned re-run)

#### Scenario: A failing bound is recorded, not widened
- **WHEN** the batched-against-incremental bound fails under the routine
- **THEN** the record carries its per-layer trace, the bound stands as written, and no tolerance is widened; a restatement rides a later change
- Proved by: the record's deviations section (planned); nothing pins the failure branch until a run exercises it
