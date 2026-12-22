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
- **THEN** it allocates the decoder key/value cache slot before the engine reaches a request path, for one window, with its capacity at the checkpoint's maximum decode positions and no committed positions
- Proved by: host test `startup_allocates_the_slot_from_the_checkpoint_config` in `crates/colcheia-audio-server`, which asserts the slot's one window, its capacity at the checkpoint's maximum decode positions, and no committed positions; the device's configured float dtype is kept by the load-order host test `startup_loads_the_fixture_through_the_registry_and_configures_the_device_before_any_piece` in `crates/colcheia-audio-server`

#### Scenario: A reset slot decodes identically to a fresh allocation
- **WHEN** a decode runs on a slot that served a previous request and was reset before reuse
- **THEN** its logits are bitwise identical to the same decode on a freshly allocated cache
- Proved by: host test `reset_slot_decodes_identically_to_a_fresh_cache` in `crates/colcheia-whisper`

#### Scenario: The cache-length invariance property holds for the slot
- **WHEN** the unfilled positions of a working slot are filled with a non-zero value before a decode step reads them
- **THEN** the decode result stays bitwise identical to a clean run, and the dependence of slot reuse on in-place cache-write aliasing on the HIP backend remains marked ASSUMED in the cache module's documentation
- Proved by: the conformance harness's `decoder_cache_identity` mode (the poisoned incremental decode bitwise-equal to the clean decode) in `crates/colcheia-whisper/src/bin/conform.rs` and host test `cache_controls_hold_at_a_beam_batch_on_the_host_backend` in `crates/colcheia-whisper/src/decoder/generate.rs`

### Requirement: The cache-taking decode entry is a method on a decode trait

The decode entry point that consumes the executor-allocated slot SHALL be a
method on a decode trait in the model crate, taking the slot as a
parameter; the decode setup SHALL be written once behind that method; and
the existing free decode functions SHALL keep their exact signatures and
behavior in this change, their refactor onto the trait being a later,
separate change.

#### Scenario: The slot decode runs through the trait method
- **WHEN** a decode runs on the executor-allocated slot
- **THEN** it runs as the decode trait's cache-taking method with the slot as its parameter, through the setup the trait writes once — the forced prefix, the request validation and the cache binding
- Proved by: host test `reset_slot_decodes_identically_to_a_fresh_cache` in `crates/colcheia-whisper`

#### Scenario: The existing free functions keep their shape
- **WHEN** the decode trait and its cache-taking method land beside the existing free decode functions
- **THEN** the free functions keep their exact signatures and bodies, their callers keep compiling, and `beam_decode` is untouched
- Proved by: the crate's existing host tests, including `cache_controls_hold_at_a_beam_batch_on_the_host_backend` in `crates/colcheia-whisper/src/decoder/generate.rs`, green with the free functions unedited
