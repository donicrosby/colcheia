# model-configuration Delta

## ADDED Requirements

### Requirement: The decode cache is allocated once at startup and reset between requests

The executor SHALL allocate the decoder key/value cache once at startup
from the checkpoint's configuration, one slot per admitted inference, and
SHALL reset the slot between requests instead of reallocating it. The
cache-length invariance property SHALL hold for a reset slot: unfilled
positions cannot leak into attention. The slot's dependence on in-place
cache-write aliasing on the HIP backend remains ASSUMED and stays guarded
by the cache-identity conformance proof.

#### Scenario: The slot is allocated at startup from the checkpoint's configuration
- **WHEN** the executor starts an engine for a checkpoint
- **THEN** it allocates the decoder key/value cache slot before the engine is handed to any request path, with self-attention buffers spanning the checkpoint's decoder layer count at its maximum decode positions, in the device's configured float dtype
- Proved by: host test `startup_allocates_the_slot_from_the_checkpoint_config` in `crates/colcheia-audio-server` (planned; not built)

#### Scenario: A reset slot decodes identically to a fresh allocation
- **WHEN** a decode runs on a slot that served a previous request and was reset — committed length zero, unfilled positions re-filled
- **THEN** its logits are bitwise identical to the same decode on a freshly allocated cache
- Proved by: host test `reset_slot_decodes_identically_to_a_fresh_cache` in `crates/colcheia-whisper` (planned; not built)

#### Scenario: The cache-length invariance property holds for the slot
- **WHEN** the unfilled positions of a working slot are filled with a non-zero value before a decode step reads them
- **THEN** the decode result stays bitwise identical to a clean run, and the dependence of slot reuse on in-place cache-write aliasing on the HIP backend remains marked ASSUMED in the cache module's documentation
- Proved by: the conformance harness's `decoder_cache_identity` mode (the poisoned incremental decode bitwise-equal to the clean decode) in `crates/colcheia-whisper/src/bin/conform.rs` and host test `cache_controls_hold_at_a_beam_batch_on_the_host_backend` in `crates/colcheia-whisper/src/decoder/generate.rs`
