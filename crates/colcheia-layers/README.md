# colcheia-layers

The shared device building blocks the models compose: a direct multi-head
attention kernel, a KV cache with slot bookkeeping, and a direct
layer-normalization kernel.

## What it does

A decode loop needs control the high-level layers do not expose:
per-position queries against a cache, explicit cache writes, and
visibility into how often a direct path declines. These kernels give that
control. All tensors run on burn with CubeCL kernels beneath,
backend-agnostic by construction.

The KV cache owns the decode loop's memory: per-layer key and value
buffers with one committed length and one capacity shared across the
batch's slots, beam reordering after a search step, and a whole-cache
reset that zeroes the committed length and refills each unfilled
self-attention position with zero.

## What lives here

- `attention_direct`: the direct attention path and its eligibility —
  dtype, shape and same-device consistency, never a runtime match.
- `cache`: `KVCache` and its `CacheError` — allocation, whole-cache
  reset and beam reordering.
- `layernorm_direct`: the direct layer normalization, its path selection
  (`LAYERNORM_PATH`) and its decline counter (`decline_count`).

Belongs elsewhere: a whole model block belongs to the model crate; decode
policy (greedy or beam) belongs to the decoder; anything specific to one
model belongs to that model's crate.

## Using it

The direct kernels are opt-in: a caller checks eligibility and composes
the framework's own layer when the direct path declines. The decline
counter records how often that happens, and the composition is what the
conformance records read.

Allocate a `KVCache` once for the decode's capacity and reuse it across
decodes: `reset` restores the whole cache for the next decode, and
`reorder_beams` applies the beam search's mapping after a step. The cache
is built in the device's configured float dtype; a cache and the tensors
fed to it must share one device configuration.

## What it does not do

No runtime is excluded: the kernels compile for every runtime CubeCL
supports. The layers know no model: every shape arrives per call.
