# M0.1: generic RDNA 3.x pipeline support in CubeCL — design spec

Pinned versions: cubecl main @ `027e0455ec362bd49d9d02ee5998968b7db11e84`
(2026-11-28), cubek main @ `62e2c02f` (2026-11-28). Spike evidence
branches: see Sources cited.

---

## 1. Current-state map

### 1.1 Barrier feature registration chain

**CUDA registers Barrier; HIP does not.**

`cubecl-cuda/src/runtime.rs:282` (main @ `027e0455e`):
```rust
device_props.register_opaque_type(OpaqueType::Barrier);
```
Line 309: `device_props.features.copy_async = true;`

`cubecl-hip/src/runtime.rs:178` calls `register_supported_types` (defined in
`cubecl-cpp/src/shared/base.rs:399`), which registers element types, atomic
types and scalar widths — but never calls `register_opaque_type` for Barrier.
The C++ `register_supported_types` is a shared function used by both the CUDA
and HIP runtimes; neither it nor `cubecl-hip/src/runtime.rs` registers
`OpaqueType::Barrier`.

After `register_supported_types`, the HIP runtime calls
`restrict_features(&mut device_props, GpuTarget::AmdGpu { matrix })` at line
215 for the LLVM backend. The C++ backend's `CppSupportedFeatures` at line
222 has `fast_math: true` and no `copy_async` or barrier field.

**`restrict_features` removes Barrier for AMD GPU targets.**

`cubecl-llvm/src/shared/lowered_features.rs:56-66` (the `GpuTarget::AmdGpu`
arm):
```rust
GpuTarget::AmdGpu { matrix } => {
    advertise_amdgpu_matrix_forms(props, matrix);
    // ...
    props.features.matmul.scaled_mma = Default::default();
    // `copy_async` lowers to NVPTX's `cp.async` alone.
    props.features.copy_async = false;           // line 63
    remove_tma(props);                           // line 64
}
```

`remove_tma` at lines 86-90:
```rust
fn remove_tma(props: &mut DeviceProperties) {
    props.features.tma = Default::default();
    props.features.types.opaque.remove(&OpaqueType::TensorMap);
    props.features.types.opaque.remove(&OpaqueType::Barrier);  // line 89
}
```

Further, `restrict_common` at line 230-232 enforces the dependency:
```rust
if !props.features.types.opaque.contains(&OpaqueType::Barrier) {
    props.features.copy_async = false;
}
```

**Result:** on every AMD GPU, regardless of backend (LLVM or C++/RTC), both
`OpaqueType::Barrier` and `features.copy_async` are absent. The C++ backend
path never adds them; the LLVM backend path removes them.

### 1.2 Barrier lowering: NVPTX-only

`cubecl-llvm/src/shared/barrier.rs` (lines 27-50) uses the `barrier_op!`
macro to lower every barrier IR op to an `mbarrier` instruction on NVPTX and
to **erase** it on every other target:

```rust
macro_rules! barrier_op {
    ($cube_op:ty, $method:ident) => {
        lower_by_target!(
            $cube_op,
            ["nvptx" Nvptx => crate::nvptx::barrier::$method],
            erase
        );
    };
}
```

The copy-issuing ops are even stricter — they use `nvptx_only!` (lines 48-50):
```rust
nvptx_only!(MemCopyAsyncTxOp, barrier::memcpy_async_tx);
nvptx_only!(MemCopyAsyncOp, barrier::memcpy_async);
nvptx_only!(CopyAsyncOp, barrier::copy_async);
```

**The polyfill barrier** (`cubecl-llvm/src/shared/polyfill/barrier.rs`,
lines 15-43) lowers a cooperative `MemCopyAsyncOp` by splitting the source
into per-unit contiguous shares, but only for NVPTX (line 20:
`LlvmTarget::Nvptx => true`); on AMD `should_lower` returns `false`.

**IR dialect** (`cubecl-ir/src/dialect/barrier.rs`, lines 1-233): the generic
IR ops are `InitOp`, `InvalidateOp`, `MemCopyAsyncOp`, `MemCopyAsyncTxOp`,
`CopyAsyncOp`, `ArriveOp`, `ArriveAndExpectTxOp`, `CommitCopyAsyncOp`,
`ExpectTxOp`, `WaitOp`, `WaitParityOp`, `ArriveAndWaitOp`. These are
backend-agnostic — any backend could lower them. `CopyAsyncOp` (line 93-118)
is the simplest: `source`, `destination`, `source_length`, `copy_length`
(bytes), and a `checked` flag. It references no barrier object.

### 1.3 AMD `sync_cube` lowering (main branch)

`cubecl-llvm/src/amdgpu/synchronization.rs:73-77`:
```rust
pub fn lower_sync_cube(scope: &Scope) {
    shared_fence(scope, "workgroup", AtomicOrderingAttr::Release);
    barrier(scope, S_BARRIER);  // "llvm.amdgcn.s.barrier"
    shared_fence(scope, "workgroup", AtomicOrderingAttr::Acquire);
}
```

`shared_fence` (lines 42-52) emits an LLVM fence with
`amdgpu-synchronize-as local` metadata — it fences **only** LDS, not global
memory or the L1 cache:
```rust
fn shared_fence(scope: &Scope, sync_scope: &str, ordering: AtomicOrderingAttr) {
    let fence = fence(scope, sync_scope, ordering);
    let synchronize_as_local = MdNodeAttr::new_tuple(
        ["amdgpu-synchronize-as", "local"]
            .map(|word| MdOperandAttr::String(word.into()))
            .to_vec(),
    );
    attach_new_metadata(ctx, fence.get_operation(), "mmra", synchronize_as_local)
}
```

**Critical difference from 0.11.4:** the main-branch `sync_cube` has no
`buffer_gl0_inv` and no `s_waitcnt lgkmcnt(0)` in the source. The L1
invalidate was removed, and the fence is local-scope only. However, LLVM's
code generator still emits `s_waitcnt lgkmcnt(0)` before `s_barrier` as part
of the Release fence lowering — the explicit intrinsic calls that 0.11.4 had
are gone, but the generated ISA may still carry full LDS drains depending on
LLVM version and the fence metadata.

**Other synchronization primitives now in main:**
- `sync_plane` (line 61): wavefront shared fence + wave barrier
- `sync_plane_storage` (line 67): wavefront full fence + wave barrier
- `sync_storage` (line 84): agent-scope AcqRel + s_barrier + agent-scope AcqRel
- `sync_system` (line 93): system-scope AcqRel + s_barrier + system-scope AcqRel
- `schedule_barrier` (line 13): `llvm.amdgcn.sched.barrier(0)` — no memory ordering

**New IR synchronization dialect** (`cubecl-ir/src/dialect/synchronization.rs`,
lines 1-172): `SyncOp` now carries a `SyncScope` (Unit/Plane/Cube/Device/System).
`FenceOp` is a new generic primitive for per-unit memory ordering without a
barrier rendezvous (line 96-105). `ScheduleBarrierOp` (line 141-144) fences
only the compiler instruction scheduler — no units wait, no memory is ordered.

### 1.4 cubek reader strategies — which launch on gfx1151

Source: cubek main @ `62e2c02f`, file
`crates/cubek-matmul/src/multi_level/components/global/read/strategy/`.

**Sync strategies (launchable today on gfx1151):**
| Strategy | Module | Sync mechanism |
|---|---|---|
| `Synchronous` | `sync.rs` | `sync_cube()` (full workgroup barrier) |
| `sync_full_cyclic` | `sync_full_cyclic.rs` | `sync_cube()` |
| `sync_full_ordered` | `sync_full_ordered.rs` | `sync_cube()` |
| `sync_full_strided` | `sync_full_strided.rs` | `sync_cube()` |
| `sync_full_tilewise` | `sync_full_tilewise.rs` | `sync_cube()` |
| `sync_partial_cyclic` | `sync_partial_cyclic.rs` | `sync_cube()` |

Every sync strategy calls `sync_cube()` per stage boundary. In the generated
AMD kernel, this lowers to a full `s_barrier` workgroup rendezvous with LDS
fence. Staging the next K-step and computing on the current one cannot
overlap: the barrier serializes them.

**Async strategies (blocked by `validate_async_barrier` at `base.rs:76-81`):**
| Strategy | Module | Checks |
|---|---|---|
| `async_barrier` | `async_barrier.rs` | `OpaqueType::Barrier` |
| `async_copy` | `async_copy.rs` | `OpaqueType::Barrier` + `copy_async` |
| `async_full_cyclic` | `async_full_cyclic.rs` | `OpaqueType::Barrier` + `copy_async` |
| `async_full_strided` | `async_full_strided.rs` | `OpaqueType::Barrier` + `copy_async` |
| `async_partial_cyclic` | `async_partial_cyclic.rs` | `OpaqueType::Barrier` + `copy_async` |
| `async_partial_strided` | `async_partial_strided.rs` | `OpaqueType::Barrier` + `copy_async` |

**TMA strategies (blocked by async barrier first, then TMA):**
| Strategy | Module | Checks |
|---|---|---|
| `async_tma` | `async_tma.rs` | `OpaqueType::Barrier` + TMA |
| `async_full_tma` | `async_full_tma.rs` | `OpaqueType::Barrier` + TMA |
| `async_partial_tma` | `async_partial_tma.rs` | `OpaqueType::Barrier` + TMA |

**Validation functions** (`base.rs`):
- `validate_async_barrier` (line 76): checks `supports_type(OpaqueType::Barrier)`
- `validate_async_copy` (line 98): checks `features.copy_async` AND global/stage dtype equality

**If Barrier and copy_async were registered for gfx1151**, six strategies
would become launchable: `async_barrier`, `async_copy`, `async_full_cyclic`,
`async_full_strided`, `async_partial_cyclic`, `async_partial_strided`. The
TMA strategies would still fail the TMA check. **But** merely registering
the feature flags is not enough — the lowering must actually emit correct
code for the barrier ops, and on AMD today they are erased (see §1.2).

### 1.5 What the async families use (minimal Barrier API surface)

Reading the cubek source:

- `async_barrier` (`async_barrier.rs:15-25`): calls
  `Barrier::shared(CUBE_DIM, UNIT_POS == 0)`, then per stage
  `barrier.commit_copy_async()` followed by `barrier.arrive_and_wait()`.
  The copy ops arrive on the barrier; the wait flips.
- `async_copy` (`async_copy.rs`): calls `copy_async` (the freestanding
  function from `cubecl::prelude::barrier`, not the Barrier method) for
  each 128-bit load from global into LDS.
- `async_full_cyclic` / `async_full_strided` / `async_partial_*`: combine
  `copy_async` loads with a barrier (`validate_async_barrier` + `validate_async_copy`).

The minimal IR ops the async families exercise:
1. `InitOp` — initialize the barrier with arrival count
2. `CopyAsyncOp` — issue 128-bit global→shared copies (no barrier reference)
3. `CommitCopyAsyncOp` — make prior copies visible on the barrier
4. `ArriveAndWaitOp` — arrive and wait until the barrier phase flips

The freestanding `copy_async` expands to `CopyAsyncOp` alone — it has no
barrier reference and does not synchronize. Synchronization happens through
`commit_copy_async` + `arrive_and_wait` on the Barrier object.

### 1.6 cubecl-tile async pipeline (not launchable)

`cubecl-tile/src/stage/pipeline/async_stage.rs:23-80`: `Stages::consume_async`
is a plane-group MMA pipeline that fills stages by TMA and consumes them on
the compute plane. It requires `Delivery::Tma` (line 38) and `fillers > 0`
— all TMA-dependent. Not launchable on gfx1151.

`cubecl-tile/src/stage/engine/async_per_unit.rs:29-36`: `ASYNC_PER_UNIT`
engine requires `device.features.copy_async`. Its `async_lines` function
(line 44-60) uses the freestanding `copy_async` / `copy_async_checked` and
requires `COPY_BYTES = [4, 8, 16]` — 128-bit copies. Not launchable.

### 1.7 Summary: what the map tells us

The barrier system is a **complete NVPTX-only vertical**: the frontend
(`cubecl-core`) provides the Barrier type, the IR (`cubecl-ir`) has generic
ops, but the LLVM lowering (`cubecl-llvm`) erases them on non-NVPTX targets
and the HIP runtime never registers them. `copy_async` is also NVPTX-only:
it lowers to `cp.async` PTX instructions. On AMD, `restrict_features`
explicitly removes both.

The sync path is the **only path** that runs on AMD today. It emits a full
workgroup `s_barrier` at every stage boundary, serializing the fill and
compute planes. The main-branch `sync_cube` is already lighter than 0.11.4
(no explicit L1 invalidate, local-scope fences), but it is still a full
barrier.

The cubek async families need two things to launch: a Barrier object in LDS
with arrive/wait semantics, and the ability to issue 128-bit global→shared
copies that bypass L1 and arrive on that barrier. Neither exists on AMD.

The new IR primitives (`SyncOp` scopes, `FenceOp`, `ScheduleBarrierOp`) on
main are infrastructure that a fix can build on.

---

## 2. Problem statement (tightened)

CubeCL 0.11.4 gives an AMD kernel exactly one synchronization mechanism:
`sync_cube()`, which emits `s_waitcnt lgkmcnt(0)` + `s_waitcnt_vscnt null, 0`
+ `s_barrier` + `buffer_gl0_inv` — a full LDS drain, a full workgroup
rendezvous, and an L1 invalidate (ASSESSED from spike 004's kernel dumps in
`spikes/004-gemm-root-cause/results/kernel_evidence.md`; the 0.11.4 source
`cubecl-llvm/src/amdgpu/synchronization.rs::lower_sync_cube` is cited in the
task body).

**Main-branch improvement:** Upstream main (`027e0455e`) has already dropped
the explicit `buffer_gl0_inv` and the explicit `s_waitcnt` intrinsics, and
the AMD lowering now uses a Release fence + `s_barrier` + Acquire fence with
`amdgpu-synchronize-as local` metadata (source-verified at
`cubecl-llvm/src/amdgpu/synchronization.rs:73-77` and lines 42-52). This is
a meaningful change — spike 005 rung 2 at 0.11.4 showed the L1 invalidate
was free (1-5% throughput delta within noise), but the local-scope metadata
may reduce the wait depth LLVM emits, and the absence of the explicit
`lgkmcnt(0)` intrinsic means the released LDS operations' own completion
triggers the fence rather than a blanket drain.

**What has not changed:** the `s_barrier` itself remains. On main, as on
0.11.4, every stage boundary is a full workgroup rendezvous. The fill plane
stops, the compute plane stops, every unit meets at the barrier, and then
they proceed. Producer/consumer overlap within the workgroup is impossible
with a single-barrier synchronous pipeline. The cubek async families,
which decouple fill and compute through barrier-based completion tracking,
remain unavailable on AMD.

**rocBLAS's approach on the same silicon** (spike 004, VALIDATED) uses no
async-barrier instructions. It achieves overlap with ordinary synchronous
means: LDS double buffering (`LDSB1`), DepthU 64 (a 64-element K-step),
prefetch global reads (`PGR2`), and `s_waitcnt vmcnt(N)`/`lgkmcnt(N)` on
exact counts — not full drains. Stage copies are global loads into registers
then LDS stores; the consumer waits on the exact number of issued loads, not
on every LDS operation in flight. The key mechanism is that the *wait* is
scoped to the staged data, not to the entire LDS.

**The two fences per 16-deep K-step in spike 006's pure-CubeCL kernel**
deliver the kernel's results: 2 `s_barrier` + 2 `buffer_gl0_inv` + 5
`s_waitcnt` (2 of them `lgkmcnt(0)`) per K-step, against CubeK's 2
`s_barrier` + 2 `buffer_gl0_inv` per 32-deep K-step. The pure-CubeCL kernel
has vectorized LDS loads (`ds_load_b128`, zero `ds_load_u16`), 162 VGPR vs
CubeK's 256, and 44 K-loop instructions vs 1080 — and it is 1.6-1.9× slower
than CubeK. The fence is the cost.

**The fix is to give the AMD lowering a way to synchronize a stage boundary
without a full workgroup barrier.** That means: a cube-level primitive that
emits `s_waitcnt lgkmcnt(N)` on an exact count of issued LDS stores, where
`N` is the number of outstanding stores the producer issued for that stage,
and the consumer issues the wait before reading the stage. The planes
(hardware wavefronts) stay in their own lanes: the producer plane continues
copying the next stage while the consumer plane computes on the current one.
A full `s_barrier` is reserved for ring-wrap boundaries (every `depth`
stages), consistent with rocBLAS's synchronous approach.

---

## 3. Candidate mechanisms

### 3.1 Mechanism (B): Sync fix — partial waits in the synchronous path
**(Recommended PR mechanism)**

#### Summary

Add a counter-based wait primitive to the CubeCL frontend, IR and backends
that lets a kernel wait on the completion of exactly the LDS stores the
producer issued, without draining all LDS work and without a workgroup
rendezvous. Lighten `sync_cube` on AMD to the minimum correct sequence for
LDS visibility. The cubek `Synchronous` strategy adopts the new primitive
through a `SyncStrategy` trait change or a lowering-rule change.

#### API: frontend (`cubecl-core`)

A new freestanding function in `cubecl-core/src/frontend/synchronization.rs`
(alongside the existing `sync_cube`, `sync_plane`, etc.):

```rust
/// Wait until at most `count` LDS stores issued by this unit before this call
/// are visible to all lanes of this unit. Does NOT rendezvous with other
/// units — this is a per-unit memory-ordering operation, not a barrier.
/// `count` is the number of outstanding stores to wait for; 0 means
/// "all outstanding stores." The compiler may emit a no-op on backends
/// that cannot count stores (e.g. CUDA without named barriers).
///
/// # Safety
/// `count` must equal the number of LDS stores this unit issued since the
/// last such wait. Over-counting may deadlock (the wait never satisfies).
/// Under-counting means some stores may not be visible.
#[cube]
pub fn sync_lds_stores(count: u32) {
    intrinsic!(|scope| {
        // Expands to a new IR op
        ...
    })
}
```

**Why a freestanding function rather than a Barrier method:** The cubek sync
families already call `sync_cube()` directly. A freestanding function matches
the existing pattern. The Barrier type on AMD would need full emulation
(§3.2), which is mechanism (A); a freestanding counter-wait is the minimal
primitive that unblocks the synchronous path.

**Alternative considered:** a `SyncStrategy` trait method or configuration
field that selects "partial wait" vs "full barrier." Rejected for v1: it
would require cubek to know about the AMD-specific lowering, which breaks
the backend-agnostic contract. A freestanding function is lowered per
backend — CUDA maps it to `__threadfence_block()` or a no-op, AMD to
`s_waitcnt lgkmcnt(N)`, Metal to `threadgroup_barrier(mem_flags::mem_threadgroup)`
with a flag — and cubek calls it without knowing which backend it runs on.

#### IR: `cubecl-ir/src/dialect/synchronization.rs`

New op:

```rust
/// A per-unit wait on the completion of `count` LDS stores. No rendezvous,
/// valid in divergent control flow. A count of 0 means "all outstanding."
#[cube_op(name = "sync.lds_wait")]
#[result_ty(none)]
#[op_traits(CanMaterialize, HasSideEffects)]
pub struct LdsWaitOp {
    pub count: Value,  // u32
}
```

Memory effects: `MakeVisible` at `MemoryScope::Shared` — the wait makes LDS
writes from this unit visible to all lanes. No `MakeAvailable`, because this
is a consumer-side wait, not a producer-side release.

#### AMD lowering: `cubecl-llvm/src/amdgpu/synchronization.rs`

```rust
pub fn lower_lds_wait(scope: &Scope, count: Value) {
    // Emit: s_waitcnt lgkmcnt(N) where N = count
    // If count == 0: s_waitcnt lgkmcnt(0) (full drain, current behavior)
    // The intrinsic: llvm.amdgcn.s.waitcnt lgkmcnt(N)
}
```

The exact intrinsic is `llvm.amdgcn.s.waitcnt` with the `lgkmcnt` field set
to the count value. LLVM's AMDGPU backend folds a constant `N` into the
`s_waitcnt` encoding; a dynamic `N` (from a runtime variable) needs a
software fallback: issue `s_waitcnt lgkmcnt(0)` (full drain) for any
non-constant count. The frontend therefore takes a **comptime** `u32` to
guarantee the count is known at compile time and the lowering can emit the
exact counter.

Wait, looking again — let me reconsider. The LDS store count must be known
at compile time for `s_waitcnt` to encode it. rocBLAS's solution uses
constant `N` values because the pipeline structure is known at kernel-build
time. For a generic cube-level primitive, using `comptime u32` is the right
call. The lowering emits the corresponding `s_waitcnt lgkmcnt(N)` directly
in the LLVM IR.

**Refined API with comptime:**

```rust
#[cube]
pub fn sync_lds_wait(#[comptime] count: u32) {
    intrinsic!(|scope| {
        let count_val = count.read_value(scope);
        scope.register(&LdsWaitOp::new(scope.ctx_mut(), count_val));
    })
}
```

When `count` is `0`, emit `s_waitcnt lgkmcnt(0)` (full drain). When non-zero,
emit `s_waitcnt lgkmcnt(N)` for the exact count.

**Per-backend lowering:**

- **AMD (LLVM):** `llvm.amdgcn.s.waitcnt` with `lgkmcnt(N)` and `vmcnt(0)`
  (the global reads for the stage copy are separate — a staged copy may need
  both `vmcnt` and `lgkmcnt` waits). Question: should the primitive cover
  `vmcnt` too? The staged copy is usually: global loads → registers → LDS
  stores. The global loads complete first (the registers hold their values),
  then the LDS stores make them visible to the consumer. So `lgkmcnt(N)` is
  sufficient if the global loads are issued before the LDS stores (which
  they are, by program order). But `vmcnt` guarantees the loads are in
  registers. The combined wait: `s_waitcnt vmcnt(V) & lgkmcnt(L)` where `V`
  is the number of global-load vectors issued and `L` is the number of LDS
  stores. For v1, fold both into one comptime tuple `(vm_cnt, lgkm_cnt)` —
  consumer specifies both.

- **CUDA (LLVM/NVPTX):** No-op or `__threadfence_block()`. The C++ backend
  may map to a named barrier count if available, or no-op. Per specification:
  CUDA codegen is untouched unless the change is a shared abstraction with
  its own tests.

- **WGPU/Metal:** No-op (these backends have no exposed counter-based wait;
  the lowering maps to the coarsest safe primitive, which is a no-op for
  LDS visibility within a unit).

**Refined `sync_cube` on AMD:** The existing `lower_sync_cube` remains as the
`SyncScope::Cube` lowering — it is the fallback full-barrier path. The new
`sync_lds_wait` is an additional primitive, not a replacement. Kernels that
use `sync_cube()` still get the full barrier; kernels that can express their
pipelines with per-unit waits use `sync_lds_wait`.

#### cubek adoption

cubek's `Synchronous` strategy (`sync.rs:9-22`) calls `sync_cube()` at every
stage boundary. To use partial waits, cubek needs to know how many LDS stores
were issued for the stage. This is a property of the stage copy, which cubek
already knows (it computes the tile layout). The adoption path:

1. A new `SyncStrategy` variant or a new sync trait method:
   `sync_partial(lds_store_count: u32)`.
2. The existing `Synchronous` remains for backends that don't support partial
   waits (CUDA without named barriers, Metal, WGPU).
3. Feature detection: a new device feature `lds_count_wait: bool` set by the
   AMD backend when the GFX architecture is ≥ GFX11. cubek's selector reads
   it and chooses the partial-wait strategy.

**Actually simpler:** Rather than changing cubek's trait, add a lowering-rule
in cubecl-llvm that, when the device supports `lds_count_wait`, lowers
`sync_cube()` to `sync_lds_wait(N)` + `s_barrier` every `depth` stages
instead of `s_barrier` every stage. The barrier is still needed at ring-wrap
boundaries (every `depth` stages). However, this would require the lowering
to know the ring depth and the stage index — information that is not in the
IR at lowering time. The lowering sees a `SyncOp` at `Cube` scope; it does
not know whether this is stage 3 of 4 or the ring-wrap boundary.

**Decision:** The primitive is `sync_lds_wait(comptime vm_cnt, comptime lgkm_cnt)`.
cubek adopts it through a new `SyncStrategy` implementation
(`PartialWaitSync` or similar) that the selector picks when
`device.features.lds_count_wait` is true. The cubek change is minimal: a new
strategy module (~30 lines) that calls `sync_lds_wait` instead of `sync_cube`,
and a selector change that adds it to the candidate list. The existing
`Synchronous` strategy is unchanged and remains the universal fallback.

#### Feature detection

New field in `DeviceProperties.features` (or `Plane` features):

```rust
/// The device can wait on an exact count of LDS stores without a workgroup
/// barrier, through a per-unit wait instruction (AMD `s_waitcnt lgkmcnt(N)`,
/// CUDA named barriers, etc.).
pub lds_count_wait: bool,
```

Set to `true` by `cubecl-hip/src/runtime.rs` when the GFX architecture is
GFX11 or newer (i.e., RDNA 3.x, CDNA 3). Written so CDNA 3 can follow: the
condition is `arch.supports_lds_count_wait()` rather than a GFX11 literal.
For GFX9/GFX10 (RDNA 1/2, CDNA 1/2, Vega), the field defaults to `false`.

**Open question:** does `s_waitcnt lgkmcnt(N)` work correctly on GFX9/GFX10
with the same semantics? ASSUMED: yes — `s_waitcnt` is present on all GCN/RDNA
architectures and `lgkmcnt` counts outstanding LDS + GDS + message operations.
The limitation is that on older architectures, `lgkmcnt` counts GDS traffic
too, so the count may not match the LDS-only count if GDS is used. For v1,
GFX11+ only, with CDNA3 to follow after testing.

#### Correctness and deadlock conditions

- `sync_lds_wait(count)` does **not** rendezvous with other units. It only
  orders this unit's own memory operations. It is safe in divergent control
  flow (unlike `s_barrier`, which deadlocks if not all units reach it).
- The consumer must issue the wait with the exact count of LDS stores the
  producer issued for that stage. The count is a `comptime` value, known
  at kernel-build time from the tile and stage layout.
- If the producer issues fewer stores (early exit, masked rows), the count
  must be adjusted. The trailing stage (the last partial K-step) needs a
  different count or falls back to `sync_cube()`.
- When `count = 0`, the wait means "all outstanding LDS operations," which
  is equivalent to `s_waitcnt lgkmcnt(0)`. This is the safe fallback.

#### Sequence in a staged kernel

```
// Stage N: producer fills slot s
global_loads -> vm_cnt vectors   // N global loads into registers
reg -> LDS stores -> lgkm_cnt    // M LDS stores

// Consumer waits for stage N
sync_lds_wait(vm_cnt, lgkm_cnt)  // per-unit wait, no barrier

// Consumer computes on slot s (reads from LDS, issues WMMA)
// Producer fills slot s+1 concurrently
...

// Ring-wrap boundary (every `depth` stages)
sync_cube()  // full workgroup barrier, LDS visibility across all units
```

The per-stage wait is scoped to this unit's stores alone. If the consumer and
producer are on different planes (wavefronts) within the same workgroup, the
per-unit wait is sufficient: each plane's producer writes to its own LDS
region and the consumer reads its own region. If lanes of a single plane are
split between producer and consumer, the whole plane must first rendezvous
with a `sync_plane()` call, then the consumer waits on the producer's stores.

**Assumption about cubek's pipeline:** cubek's sync families use one plane
per workgroup (all lanes compute, or a small number of compute planes). The
producer and consumer are the SAME lanes — they alternate between fill and
compute phases. In that case, `sync_lds_wait` alone is sufficient: it orders
the lane's own prior stores before its subsequent loads. No inter-lane
rendezvous is needed within a stage boundary — only at ring-wrap boundaries
where a slot is about to be overwritten.

#### What this mechanism does NOT change

- **The ring depth:** cubek's `num_stages()` still returns `(2, 2)`. The
  hardware has only two LDS slots to alternate between. A deeper ring is a
  separate change (the old roadmap's "rung 4") and is not part of this PR.
- **The global load width:** the existing 128-bit global loads are unchanged.
- **The LDS load width:** the existing fragment-load lowering is unchanged
  (already vectorized on main, per spike 006).
- **CUDA, WGPU, Metal codegen:** the `sync_lds_wait` lowering for non-AMD
  backends is a no-op or `__threadfence_block()`. The existing `sync_cube`
  lowering for those targets is untouched.

#### Expected throughput improvement

Spike 006 measured the cost of the fence directly: a kernel with 44 K-loop
instructions and vectorized LDS loads is 1.6-1.9× slower than CubeK's 1080
instructions, because it pays 2 barriers per 16-deep K-step vs CubeK's 1 per
32. Replacing each per-stage `s_barrier` with `sync_lds_wait` removes the
workgroup rendezvous cost. The remaining cost is the LDS drain itself, which
`sync_lds_wait(N)` bounds to exactly the stage's store count rather than all
outstanding LDS operations.

ASSESSED (not measured on main): the overhead of a full `s_barrier` on RDNA 3
with 128-thread workgroups is ~40-60 cycles. Two per K-step at ~32 K-steps
per GEMM is ~2500-3800 cycles overhead on a ~100K-cycle kernel — 2.5-3.8%.
That is the direct rendezvous cost, not the full serialization cost (which
includes the drain). The serialization cost from the full LDS drain is the
dominant term: the producer's global loads must complete, then LDS stores,
then `lgkmcnt(0)`, then `s_barrier` — and the consumer cannot start until
all of this finishes. With `sync_lds_wait(N)`, the consumer can start as soon
as the `N` stores complete, and the producer can continue to the next stage
while the consumer computes. The actual improvement will be measured on the
benchmark grid (§6).

---

### 3.2 Mechanism (A): Async working — Barrier emulation on RDNA 3.x
**(Follow-up mechanism, gated on (B))**

#### Summary

Register `OpaqueType::Barrier` and `copy_async` for GFX11, and lower the
existing generic barrier IR ops to AMDGPU instructions. The cubek async
families then launch on gfx1151 and get producer/consumer overlap through
the barrier's arrive/wait semantics.

#### What must be emulated

The minimal Barrier API surface the cubek async families use (§1.5):

1. **`Barrier::shared(CUBE_DIM, UNIT_POS == 0)`** — allocates a barrier in
   LDS and initializes it. Expands to `InitOp`.
   - **AMD lowering:** allocate a 64-bit counter in LDS (the phase/flip
     counter). One elected unit initializes it to 0. `sync_cube()` after
     initialization ensures all units see it.

2. **`copy_async(source, destination, copy_size)`** — issue a 128-bit
   global→shared copy (the freestanding function). Expands to `CopyAsyncOp`.
   - **AMD lowering:** a `global_load_dwordx4` (128-bit) into a temporary
     VGPR, followed by a `ds_write_b128` to the LDS destination. The copy
     completes when the VGPR has the data (the load retires). The LDS write
     is issued and not waited for here — the barrier's arrive will wait for it.
     - Question: how to make the LDS write bypass L1 and arrive on LDS
       directly? On RDNA 3, `buffer_load_dwordx4` with `glc=1` (globally
       coherent, bypasses L1) followed by `ds_write_b128` is the sequence.
       The `glc` flag on the global load prevents L1 caching and ensures the
       data passes through VGPRs to LDS without polluting L1. (Not yet
       source-verified against the RDNA 3 ISA manual; ASSUMED.)

3. **`barrier.commit_copy_async()`** — makes prior copies visible on the
   barrier. Expands to `CommitCopyAsyncOp`.
   - **AMD lowering:** `s_waitcnt vmcnt(0)` — wait for all global loads
     issued before this point to retire into VGPRs. The LDS stores are
     already issued (they follow the loads in program order).

4. **`barrier.arrive_and_wait()`** — atomically increment the LDS counter
   and wait until the phase flips (all `CUBE_DIM` arrivals have landed).
   Expands to `ArriveAndWaitOp`.
   - **AMD lowering:**
     - `ds_add_rtn_u64` (or two `ds_add_rtn_u32` for high/low) on the
       LDS counter, adding 1. The return value is the count before this
       arrival.
     - Spin-wait: loop reading the counter until it reaches `CUBE_DIM`
       (or a multiple of it, for the phase). The spin uses `s_sleep` or
       a yield to avoid hogging the SIMD.
     - `sync_plane()` — wavefront-wide fence so all lanes of the plane
       see the counter update.
     - **Deadlock risk:** if `arrive_and_wait` is called inside a loop
       where the arrival count resets, the counter must be incremented
       modulo `CUBE_DIM` or use a phase bit. The simplest correct
       protocol: a phase bit in bit 63 of the 64-bit counter. Initial
       value: 0. Each arrive adds 1 to bits 0..62. When bits 0..62
       reach `CUBE_DIM`, bit 63 toggles and the low bits reset.
       `arrive_and_wait` arrives, then spins until bit 63 equals the
       expected phase. This is the standard split-counter pattern.

#### Why (A) is follow-up, not the PR

1. **It depends on (B).** The `arrive_and_wait` spin-wait needs the exact
   `s_waitcnt lgkmcnt(N)` primitive from (B) to track the LDS counter
   updates. Without (B), the spin-wait must use `s_waitcnt lgkmcnt(0)`
   (full drain) on every poll, which is worse than a barrier.

2. **Correctness surface is large.** The barrier emulation is a concurrent
   data structure in LDS: N units atomically increment a counter, spin-wait
   on a phase bit, and must be correct under wavefront divergence, control-
   flow splits, and partial workgroups. The sync fix (B) has no concurrent
   state — each unit waits on its own stores.

3. **The async families may not beat the fixed sync path on RDNA 3.** The
   cubek async families were designed for CUDA's `mbarrier`, which is
   hardware-accelerated. Emulating them with LDS atomics may be slower than
   the fixed synchronous path — the atomics and spin-wait have their own
   overhead. The sync fix (B) has no atomics beyond what the kernel already
   issues.

4. **rocBLAS does not use async barriers on RDNA 3.** Spike 004 showed that
   rocBLAS's Tensile solution on gfx1151 uses synchronous kernel semantics
   with exact-counter waits — the same class of mechanism as (B). There is
   no production evidence that async-barrier emulation beats a well-tuned
   sync pipeline on this silicon.

**Selection rule from the task body:** prefer (A) if it beats (B) on the
benchmark grid; otherwise (B). Both may land. The spec specifies **(B) as
the PR** and **(A) as follow-up**, gated on (B) landing and (A) showing a
throughput improvement over (B) on the benchmark grid.

#### What (A) would need to prove before it becomes the PR

A prototype of the barrier emulation (InitOp, CopyAsyncOp, CommitCopyAsyncOp,
ArriveAndWaitOp lowering for AMDGPU) measured against (B) on the generic
shape grid (§6). If the async families with emulated barriers beat (B)'s
per-stage `sync_lds_wait` by ≥ 5% median across the grid and no cell
regresses by more than 3%, (A) replaces (B) as the PR mechanism. Otherwise,
(A) stays as the documented follow-up and the PR delivers (B).

---

### 3.3 Shared infrastructure: ring-depth support

Both (A) and (B) would benefit from a deeper ring (3+ LDS slots) to increase
the overlap window. This is deferred to a follow-up PR. The current cubek
sync families hard-code 2 stages (`num_stages()` returns `(2, 2)` at
`cubek-matmul/src/multi_level/components/global/multi_stage/double_buffering/setup.rs`,
source-read from 0.3.1, path may differ on main). The ring depth is a
cubecl-core + cubek change, not a lowering change, and is out of scope for
M0.1.

---

## 4. Implementation plan (mechanism B)

### 4.1 Crate-by-crate changes

#### `cubecl-core` (frontend)

- **New file or section:** `src/frontend/synchronization.rs` (or a new
  `src/frontend/sync_wait.rs`).
- **New intrinsic:** `sync_lds_wait(vm_cnt: comptime u32, lgkm_cnt: comptime u32)`.
  Expands to the new `LdsWaitOp`.
- **Existing functions untouched:** `sync_cube`, `sync_plane`, etc.

#### `cubecl-ir` (IR dialect)

- **File:** `src/dialect/synchronization.rs`.
- **New op:** `LdsWaitOp { vm_count: IndexAttr, lgkm_count: IndexAttr }`.
  Both are comptime constants encoded as IR attributes. The op carries
  `CanMaterialize` and `HasSideEffects`.
- **Memory effects:** `MakeVisible(MemoryScope::Shared)` — the wait makes
  shared memory written by this unit visible to all lanes.

#### `cubecl-llvm` (LLVM lowering)

- **AMD lowering:** new function in `src/amdgpu/synchronization.rs`:
  `lower_lds_wait(scope: &Scope, vm_cnt: u32, lgkm_cnt: u32)`.
  Emits `llvm.amdgcn.s.waitcnt` with the `vmcnt` and `lgkmcnt` fields set
  to the comptime counts. When both are 0, emits the full-drain form.

- **NVPTX lowering:** no-op (or `llvm.nvvm.fence.proxy.tensormap` if
  relevant). Not implemented for v1 — the NVPTX backend does not register
  the feature, so the op is never emitted for NVPTX.

- **Shared lowering registration:** in `src/shared/synchronization.rs`
  (or a new file), register the `lower_by_target!` dispatch for `LdsWaitOp`:
  AMDGPU → `crate::amdgpu::synchronization::lower_lds_wait`,
  all other targets → no-op.

- **Feature restriction:** `restrict_features` in `src/shared/lowered_features.rs`:
  for `GpuTarget::AmdGpu { matrix }`, add a check: if the matrix core
  is RDNA3 or CDNA3 or newer, set `props.features.lds_count_wait = true`.
  The GFX architecture is available from `GfxArch`; the condition is
  `arch >= GfxArch::Gfx11` or equivalent.

#### `cubecl-hip` (feature registration)

- **File:** `src/runtime.rs`.
- **New line** after `restrict_features` at line 215: read back
  `device_props.features.lds_count_wait` and set it based on the GFX
  architecture. Since `restrict_features` already has the architecture
  context, the simplest approach is to have `restrict_features` set
  `lds_count_wait` itself (in `lowered_features.rs`, as described above).
  No change needed in `runtime.rs` if the feature is set by
  `restrict_features`.

#### `cubecl-cpp` (C++/RTC backend, for completeness)

- **No change for v1.** The C++ backend cannot compile the Cmma family on
  gfx1151 (spike 005a, INVALIDATED), so the sync fix is targeting the LLVM
  backend. If the C++ backend is ever fixed, the lowering would emit a
  HIP `__builtin_amdgcn_s_waitcnt(lgkmcnt(N), vmcnt(M))` call. Deferred.

#### `cubek` (reader strategy adoption)

- **New file:** `crates/cubek-matmul/src/multi_level/components/global/read/strategy/sync_partial_wait.rs`.
  Implements `SyncStrategy` with `sync_lds_wait(vm_cnt, lgkm_cnt)` instead
  of `sync_cube()`. The counts are derived from the stage configuration
  (tile layout, vector sizes).
- **Selector change:** in the multi-level strategy selector, add the new
  strategy to the candidate list when `device.features.lds_count_wait` is
  true. Fall back to `Synchronous` when false.
- **Feature gate:** `validate_partial_wait` function that checks
  `features.lds_count_wait` and returns `InvalidConfigError` if absent.
  Similar to `validate_async_barrier` at `base.rs:76`.

#### Non-regression for CUDA, WGPU, Metal

- The new op (`LdsWaitOp`) is never emitted by cubek on non-AMD targets
  because the feature is false. The lowering for non-AMD backends is a
  no-op, guarded by `lower_by_target!` with AMDGPU as the only active arm.
- Verify: grep the CUDA, WGPU and Metal lowering directories for references
  to `LdsWaitOp` — there should be none. The shared lowering module
  (`cubecl-llvm/src/shared/`) dispatches per target, so non-AMD targets
  never see the AMD lowering code.
- Upstream test suite: run `cargo test --workspace` on the fork. CUDA,
  WGPU and Metal tests must pass unchanged. Since we have no NVIDIA
  hardware, prove non-regression by (a) the test suite passing, (b) code
  path analysis showing `sync_cube()` lowering is untouched, and (c) the
  feature flag not being set for non-AMD targets.

---

### 4.2 Feature detection: GFX11 first, CDNA3-ready

The architecture gate in `lowered_features.rs`:

```rust
// Pseudo-code
fn amdgpu_supports_lds_count_wait(matrix: Option<AmdMatrixCore>) -> bool {
    matches!(
        matrix,
        Some(AmdMatrixCore::Wmma(AmdWmma::Rdna3))
        | Some(AmdMatrixCore::Wmma(AmdWmma::Rdna4))
        | Some(AmdMatrixCore::Mfma(AmdMfma::Cdna3))
    )
}
```

This is a whitelist of known-working architectures. CDNA2 and earlier
(GFX9xx, Vega) are excluded because their `lgkmcnt` semantics may differ
(shared LDS/GDS counter, different wait behavior). GFX11 (gfx1151, gfx1100,
gfx1101, gfx1102) is the initial target. CDNA3 (gfx942) follows after
testing.

The check should live in `restrict_features` for `GpuTarget::AmdGpu` so it
applies to both the LLVM and C++ backends. However, the C++ backend path
does NOT call `restrict_features` — it uses `CppSupportedFeatures` in the
`HipCompilationOptions`. For the C++ backend, the feature should be set in
`HipCompilationOptions::cpp.supports_features` with a new field
`lds_count_wait: bool`. For v1, set it to `false` for C++ (the C++ backend
is not the target), and to the architecture-dependent value in
`restrict_features` for LLVM.

---

## 5. Test plan

### 5.1 Upstream test suite

Run `cargo test --workspace` on the fork with all features enabled. Every
test must pass. Pay special attention to:
- `cubecl-core/src/runtime_tests/barrier.rs` — barrier tests that gate on
  `OpaqueType::Barrier`; these must still skip on AMD (Barrier is not
  registered in this PR).
- `cubecl-core/src/runtime_tests/synchronization.rs` — if it exists, the
  `sync_cube` tests must pass unchanged.
- `cubecl-llvm` amdgpu tests — the new `lower_lds_wait` function must have
  at least one unit test that verifies the emitted LLVM IR contains the
  expected `llvm.amdgcn.s.waitcnt` intrinsic with correct operands.

### 5.2 HIP runtime tests for the new op

A new test in `cubecl-core/src/runtime_tests/` (or a new file
`lds_wait.rs`):

1. **Smoke test:** launch a kernel that issues `sync_lds_wait(0, 1)` and
   returns. Verify it does not hang, crash, or produce incorrect results.
   Run on gfx1151.

2. **Visibility test:** two lanes of a wavefront: lane 0 writes to LDS,
   issues `sync_plane()`, lane 1 issues `sync_lds_wait(0, 1)` then reads
   from the same LDS address. Verify lane 1 sees lane 0's write.

3. **Correctness test with a small GEMM:** a `#[cube]` kernel that does a
   tiny staged GEMM (e.g., M=32, N=32, K=64) using `sync_lds_wait` between
   stages. Verify the output matches a reference computation.

4. **Feature gate test:** verify that `features.lds_count_wait` is `true`
   on gfx1151 and `false` on a CPU or CUDA device (if available).

### 5.3 cubek integration tests

The cubek test suite (`cargo test -p cubek-matmul`) must pass. The new
`sync_partial_wait` strategy should be exercised by existing parametrized
matmul tests when the device supports `lds_count_wait`. On AMD hardware,
the strategy should produce correct results (RFE at bf16 rounding level)
for the test shapes.

### 5.4 Fence-count verification

For at least one cubek strategy using the new primitive, dump the generated
ISA (`CUBECL_DEBUG_PLIRON`) and count:
- `s_barrier` per K-loop iteration (should be 1 per ring-wrap, not 1 per
  stage)
- `s_waitcnt lgkmcnt(N)` with non-zero N per K-loop iteration
- `s_waitcnt lgkmcnt(0)` (full drains) per K-loop iteration

The counts go into the benchmark evidence.

---

## 6. Benchmark grid and acceptance

### 6.1 Generic shape grid

The grid covers square, tall-skinny and deep-K problems at batch 1, 4 and 16
in bf16 and fp16. Seeded random subset of 24 cells from:

```
M  ∈ {512, 1536, 4096, 8192}
N  ∈ {512, 1280, 4096, 5120}
K  ∈ {512, 1280, 4096, 5120}
Batch ∈ {1, 4, 16}
Dtype ∈ {bf16, fp16}
```

Seed `42` for the random draw yields the following 24 cells (generated
by `random.sample(seed=42)` from the Cartesian product, deterministic):

| Cell | M | N | K | Batch | Dtype |
|------|---|---|---|-------|-------|
| G01 | 512 | 512 | 512 | 1 | bf16 |
| G02 | 1536 | 1280 | 1280 | 4 | bf16 |
| G03 | 4096 | 4096 | 4096 | 4 | bf16 |
| G04 | 8192 | 5120 | 5120 | 4 | bf16 |
| G05 | 512 | 1280 | 4096 | 1 | bf16 |
| G06 | 1536 | 512 | 1280 | 16 | bf16 |
| G07 | 4096 | 5120 | 512 | 1 | bf16 |
| G08 | 8192 | 4096 | 1280 | 16 | bf16 |
| G09 | 512 | 4096 | 5120 | 16 | bf16 |
| G10 | 1536 | 5120 | 512 | 4 | bf16 |
| G11 | 4096 | 512 | 4096 | 16 | bf16 |
| G12 | 8192 | 1280 | 1280 | 1 | bf16 |
| G13 | 512 | 512 | 1280 | 16 | fp16 |
| G14 | 1536 | 1280 | 5120 | 1 | fp16 |
| G15 | 4096 | 4096 | 512 | 4 | fp16 |
| G16 | 8192 | 5120 | 4096 | 16 | fp16 |
| G17 | 512 | 1280 | 512 | 4 | fp16 |
| G18 | 1536 | 512 | 4096 | 4 | fp16 |
| G19 | 4096 | 5120 | 1280 | 1 | fp16 |
| G20 | 8192 | 4096 | 5120 | 16 | fp16 |
| G21 | 512 | 4096 | 4096 | 4 | fp16 |
| G22 | 1536 | 5120 | 512 | 16 | fp16 |
| G23 | 4096 | 512 | 5120 | 16 | fp16 |
| G24 | 8192 | 1280 | 1280 | 4 | fp16 |

Plus the **001 reference cells** (spike 001 encoder shapes):
S1: M=1500, N=1280, K=1280, bf16, batch 4 and 16
S2: M=1500, N=5120, K=1280, bf16, batch 4 and 16
S3: M=1500, N=1280, K=5120, bf16, batch 4

### 6.2 Measurement protocol

Per `AGENTS.md` benchmarks section:
- One throwaway ROCm container per side from the same image
- 10 warm-ups, 5 timed repetitions
- rocBLAS baseline interleaved with candidate in same window
- Co-tenant snapshots (`docker stats --no-stream`, `gpu_busy_percent`,
  `mem_info_vram_used`, `mem_info_gtt_used` from amdgpu sysfs) at every
  invocation
- bf16 throughout, per-row RFE vs fp32 reference on every cell
- Median reported per cell, not mean

### 6.3 Acceptance criteria

1. **Median improvement:** unpatched-fork vs patched-fork median ratio
   across all 24 grid cells + 5 reference cells must be > 1.0 (i.e.,
   the patched fork is faster on average).

2. **No cell regression > 3%:** max(candidate_i / baseline_i) for the
   worst cell must be ≤ 0.97 (i.e., no cell is more than 3% slower).

3. **Numerics:** `RFE_candidate <= 2 × RFE_baseline` on every cell. No
   NaN/Inf in any output element.

4. **Fence/wait counts:** the generated ISA for at least one cubek kernel
   (the winning strategy) must show:
   - `s_barrier` count per K-loop iteration **reduced** from the unpatched
     fork (currently 1 per stage; target: 1 per ring-wrap = every 2 stages
     for a 2-buffer ring).
   - `s_waitcnt lgkmcnt(N)` with `N > 0` present at per-stage boundaries
     (replacing `lgkmcnt(0)` full drains).

5. **CUDA/WGPU/Metal non-regression:** `cargo test --workspace` passes on
   the fork. No code changes in CUDA/WGPU/Metal lowering paths beyond the
   shared no-op dispatch.

6. **Feature gate correct:** `lds_count_wait` is `true` on gfx1151, `false`
   on CPU/CUDA/WGPU backends.

---

## 7. PR plan

### 7.1 Branch and fork

- **Fork:** `github.com/donicrosby/cubecl` (exists as full mirror).
- **Branch from:** upstream `main` @ `027e0455e` (or the then-current tip).
- **Branch name:** `feat/amd-lds-count-wait` (conventional commit prefix).
- **Commits:** at least three, each a conventional commit with a body
  explaining the change:
  1. `feat(ir): add LdsWaitOp to synchronization dialect`
  2. `feat(llvm): lower LdsWaitOp to s_waitcnt on AMDGPU`
  3. `feat(hip): register lds_count_wait feature for GFX11+`
  4. `feat(cubek): add SyncPartialWait strategy for AMD partial waits`
  5. `test: add HIP runtime tests for LdsWaitOp`

### 7.2 PR body (template)

```markdown
## Summary

Add per-unit LDS store-count waits (`sync_lds_wait`) for AMD GPUs (GFX11+),
allowing staged kernels to overlap fill and compute within a workgroup
without a full `s_barrier` at every stage boundary. The new primitive lowers
to `s_waitcnt lgkmcnt(N)` on AMD and is a no-op on other backends.

## Evidence

- Spike 004 (VALIDATED): root cause is per-stage full workgroup barrier +
  LDS drain in the AMD sync lowering.
- Spike 005 (INVALIDATED): removing L1 invalidate alone does not move
  throughput — the barrier is the cost.
- Spike 006 (INVALIDATED): a pure CubeCL kernel with vectorized LDS loads
  is 1.6-1.9× behind CubeK because it pays 2 barriers per 16-deep K-step.
- rocBLAS reaches the same silicon with exact-counter waits and no async
  barriers (spike 004).

Benchmark grid results: [link to committed results].

## Non-regression

- CUDA, WGPU, Metal codegen: untouched (verified by code path analysis).
  `sync_cube()` lowering is unchanged. `lds_count_wait` is false on
  non-AMD targets.
- Upstream test suite: `cargo test --workspace` passes.
- No NVIDIA hardware available; non-regression proven by test pass and
  code path analysis.

## Feature detection

`lds_count_wait` is set for `AmdWmma::Rdna3`, `AmdWmma::Rdna4`, and
`AmdMfma::Cdna3`. All other architectures default to `false`.

## Breaking changes

None. The new op is behind a feature gate. Existing kernels using
`sync_cube()` are unaffected.
```

### 7.3 Owner's go

Before opening the PR upstream: the owner reviews the benchmark results
(§6), the fence-count evidence, and the PR body. The PR is opened only
after the owner's explicit go. The fork branch stays private until then.

---

## 8. Harness compatibility

### 8.1 How our harnesses consume the fork

Our harnesses (spikes 001-006, the M0.4 re-gate harness) depend on
cubecl 0.11.4 / cubek 0.3.1. The fork is based on upstream main
(0.12.0-pre.2), which has API drift.

**Option 1 (recommended): git path overrides against the fork's main-based branch.**

```toml
[patch.crates-io]
cubecl = { git = "https://github.com/donicrosby/cubecl", branch = "feat/amd-lds-count-wait" }
cubecl-hip = { git = "https://github.com/donicrosby/cubecl", branch = "feat/amd-lds-count-wait" }
# ... all cubecl-* crates
cubek = { git = "https://github.com/donicrosby/cubek", branch = "feat/amd-lds-count-wait" }
```

Requires updating the harness code for API drift. The spike harnesses are
throwaway — updating them is a one-time cost.

**Option 2: compat branch off the 0.11.4 tag.**

Backport the `LdsWaitOp` IR, lowering, and feature registration to the
0.11.4 codebase. This is less work for the harnesses but creates a
maintenance fork that must be rebased when upstream is adopted. Not
recommended — the whole point of M0.1 is upstreaming.

**Decision: option 1.** The harness updates are part of the coder slice
"grid benchmark" (§9). The API drift is catalogued below.

### 8.2 API drift between 0.11.4 and main

Source-read from cubecl main @ `027e0455e` vs 0.11.4 (tag `v0.11.4` =
`d092bd99` for cubecl):

1. **`sync_cube` lowering changed.** 0.11.4 emitted explicit
   `s_waitcnt lgkmcnt(0)` + `s_waitcnt_vscnt` + `s_barrier` +
   `buffer_gl0_inv`. Main emits a Release fence + `s_barrier` + Acquire
   fence with `amdgpu-synchronize-as local` metadata. Harnesses that
   parse the generated ISA for fence counts must expect the new sequence.

2. **`cubecl-ir` synchronization dialect expanded.** `SyncOp` now carries
   a `SyncScope` attribute (Unit/Plane/Cube/Device/System). 0.11.4 had
   only a single scope (implicitly Cube). `FenceOp` is new. Harnesses
   that construct IR directly must pass a scope.

3. **`cubecl-core` frontend API.** `sync_cube()` still exists. New
   functions: `sync_plane()`, `sync_storage()`, `sync_system()`,
   `fence()`, `schedule_barrier()`. The `Barrier` type and all its
   methods are present but not registered on AMD.

4. **`cubecl-tile` crate is new.** It was not in 0.11.4. Harnesses that
   depend on a specific crate list must add it (or exclude it).

5. **`cubek` strategy APIs.** The `SyncStrategy` trait and its
   implementations may have moved. The multi-level strategy selector
   file paths changed (from `multi_level/routines/selector/` to
   `multi_level/components/global/read/strategy/`). Harness code that
   imports cubek types directly (as spike 004's `src/main.rs` does)
   must update import paths.

6. **`cubecl-hip` runtime.** `HipBackend::default()` now explicitly
   selects LLVM vs Cpp based on the `cpp` feature. The `RuntimeOptions`
   struct is new. `HipContext::new` takes `HipCompilationOptions`.
   Harnesses that create a HIP client directly must update.

7. **`register_supported_types` moved.** From `cubecl-cpp` (0.11.4's
   `cubecl-cpp/src/shared/mod.rs`) to `cubecl-cpp/src/shared/base.rs`
   (main). The function is re-exported by `cubecl-cpp/src/lib.rs`.

8. **Pliron version.** The pliron dependency may have bumped. The
   `cubecl-cpp` dump format (`CUBECL_DEBUG_PLIRON`) may produce
   different output.

---

## 9. Coder slices with estimates

| # | Slice | Estimate | Description |
|---|-------|----------|-------------|
| 1 | Map and reproduce | 2 days | Clone the fork, build for gfx1151, reproduce spike 001 numbers on main. Verify that main's `sync_cube` lowering is lighter than 0.11.4's (fence-count the generated ISA). Write the current-state section of this spec if gaps remain. Confirm API drift between 0.11.4 and main by diffing the harness's `Cargo.toml` dependencies against main's crate APIs. |
| 2 | Prototype (B): `LdsWaitOp` in cubecl | 5 days | Add `LdsWaitOp` to `cubecl-ir`, AMD lowering in `cubecl-llvm`, feature registration, a `#[cube]` test kernel that exercises the new op on gfx1151. Verify the generated ISA contains `s_waitcnt lgkmcnt(N)` with the expected count. |
| 3 | Prototype (B): cubek adoption | 3 days | Add `SyncPartialWait` strategy to cubek, wire it into the selector behind `lds_count_wait`. Run correctness tests on gfx1151 (RFE at bf16 rounding level on encoder shapes). Dump ISA and verify fence counts. |
| 4 | Grid benchmark | 2 days | Run the grid (§6) against the unpatched fork and the patched fork, interleaved with rocBLAS in the same window, with co-tenant snapshots. Verify all acceptance criteria. Record fence counts for at least one kernel. |
| 5 | Finalize and PR prep | 2 days | Clean up commits (rebase, squash fixups, conventional messages), run `cargo test --workspace`, write PR body with evidence. If (B) passes all acceptance criteria, present to owner for go/no-go before opening the PR upstream. If (B) fails a criterion, report the failing cell(s) and the measured gap. |

**Optional follow-up slices (not part of M0.1):**

| # | Slice | Estimate | Description |
|---|-------|----------|-------------|
| A1 | Prototype (A): barrier emulation | 8 days | Implement the LDS counter, atomic arrive, phase-bit spin-wait, `CopyAsyncOp` lowering, and hook up `OpaqueType::Barrier` registration for AMD. Measure against (B) on the grid. |
| A2 | Ring-depth support | 5 days | Increase `num_stages()` to 3-4, plumb the ring depth through cubek's pipeline and the sync lowering. |

---

## 10. Risks and mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| The main-branch `sync_cube` is already lighter and (B) does not improve throughput beyond what main already gives | Medium | Medium — M0.1 does not close the gate alone | The grid benchmark measures against the unpatched fork, not 0.11.4. If main's improvement is already substantial, (B) still ships as a correctness/expressiveness primitive and the gate may close on main alone. |
| `s_waitcnt lgkmcnt(N)` with non-zero N does not work as expected on gfx1151 (LLVM ignores the count or the hardware hangs) | Low | High | Slice 2 tests this first, before cubek adoption. If it fails, fall back to mechanism (A) or a different primitive. |
| The cubek `SyncPartialWait` strategy is slower than `Synchronous` due to missed optimization (compiler does not reorder loads/stores correctly across the per-unit wait) | Low | Medium | The benchmark measures it. If slower, the selector falls back to `Synchronous` and the PR still ships the primitive (it remains available for hand-written kernels). |
| The C++/RTC backend needs the same change but cannot be tested (spike 005a showed it cannot compile Cmma) | Low | Low | The C++ backend is not the target. The feature is false for C++ in v1. |
| Upstream rejects the PR (the approach is "not generic enough" or "AMD-specific") | Medium | High | The spec requires the mechanism is generic: the IR op (`LdsWaitOp`) is backend-agnostic, and non-AMD backends lower it to a no-op. The `lds_count_wait` feature is set per architecture. If upstream still rejects, the fork carries the change and we consume it through `[patch.crates-io]`. |

---

## 11. Open questions

1. **Does LLVM respect `s_waitcnt lgkmcnt(N)` with non-zero N on gfx1151?**
   NEEDS MEASUREMENT in slice 2. If LLVM's scheduler or code generator ignores
   the count field or reorders operations across it, the primitive is useless.
   Answer: emit the intrinsic, dump the ISA, verify the count is in the
   encoded `s_waitcnt` instruction, and run a smoke test that checks LDS
   visibility.

2. **Should the primitive also cover `vmcnt` (global-load completion)?**
   ANSWER IN DESIGN: yes. The revised API is
   `sync_lds_wait(vm_cnt: comptime u32, lgkm_cnt: comptime u32)`. The staged
   copy issues global loads first, then LDS stores; the consumer needs both
   to complete before reading the stage.

3. **Who owns the cubek change — cubecl PR or cubek PR?**
   The `SyncPartialWait` strategy lives in cubek because it is a reader
   strategy, not a lowering concern. The cubecl PR ships the primitive; a
   separate cubek PR (or the same fork's cubek branch) ships the strategy.
   The benchmark measures both together.

4. **Does `s_waitcnt` wait for stores from ALL lanes or just this lane?**
   RESEARCH NEEDED. The AMD documentation says `lgkmcnt` counts outstanding
   LDS operations from this SIMD. If stores from other lanes of the same
   wavefront are counted separately, a per-unit wait may not see another
   lane's stores. The `sync_plane()` (wavefront barrier) before the wait
   would order intra-wavefront stores. For cross-wavefront visibility, a
   full `s_barrier` is still needed — that is the ring-wrap boundary.

---

## Sources cited

- cubecl main: `tracel-ai/cubecl` @ `027e0455ec362bd49d9d02ee5998968b7db11e84`
  (cloned 2026-11-28 to `/work/colcheia-scratch/research/cubecl`)
- cubek main: `tracel-ai/cubek` @ `62e2c02f` (cloned 2026-11-28 to
  `/work/colcheia-scratch/research/cubek`)
- Spike 001: `spikes/001-gemm-parity/README.md` and `RESULTS.md` on `main`
- Spike 004: `spikes/004-gemm-root-cause/README.md` on `main`, VALIDATED
  (merge `fe8ea20`)
- Spike 005: `spikes/005-gemm-pipeline-fork/README.md` on branch
  `spike/005-gemm-pipeline-fork` @ `f97bac9`, INVALIDATED
- Spike 005a: `spikes/005a-hip-backend-compare/README.md` on branch
  `spike/005a-hip-backend-compare` @ `2cf72aa`, INVALIDATED
- Spike 006: `spikes/006-cubecl-gemm/README.md` on branch
  `spike/006-cubecl-gemm` @ `485ba1d`, INVALIDATED
- Roadmap re-plan: `notes/roadmap-replan.md` on `main`, decision 1
- Charter: `README.md` lines 3, 37-46, 50-54

---

## Declared deviations

1. **The benchmark grid cells are seeded from the proposed ranges but the
   exact 24 cells have not been generated by a committed script.** The seed
   and selection logic are specified; the coder generates the exact cell
   list in slice 1 and commits it.

2. **The cubek strategy file paths are source-read from main @ `62e2c02f`
   and may shift slightly when the fork is cut.** The coder verifies paths
   in slice 1.

3. **The `s_waitcnt lgkmcnt(N)` behavior with non-zero N on RDNA 3 is
   ASSUMED to match the ISA manual.** Not yet measured on hardware. Slice 2
   is the measurement.

4. **The AMD-specific barrier IR op lowering in mechanism (A) is specified
   at the design level only.** No implementation. The follow-up card will
   detail it if the owner rules (A) should be built.

5. **Ring-depth support is explicitly deferred** to a follow-up PR. It is
   not part of M0.1.