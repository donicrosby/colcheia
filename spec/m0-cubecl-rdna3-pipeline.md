# M0.1: generic RDNA 3.x pipeline support in CubeCL — design spec

**Status: Closed 2026-12-01.** The premise — that the rocBLAS gap on
gfx1151 is a synchronisation or selection problem in cubecl/cubek that a
mechanism in this project could close — was tested and the answer is no.
Upstream's tile-DSL kernels on burn `main` reached parity on their own, and
the project reaches them by a pin bump. The close-out is §13.

Pinned versions at close: burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`
(0.23.0-pre.3), cubecl `1f933c32852973c052e2eac3ae08eb62235aa725`
(0.12.0-pre.2), cubek `736edc96064e5a5e8ac3cd19d47dd41dfef842dd`
(0.4.0-pre.2). Original pins at design time: cubecl main @
`027e0455ec362bd49d9d02ee5998968b7db11e84` (2026-11-28), cubek main @
`62e2c02f` (2026-11-28). Spike evidence branches: see Sources cited.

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
`sync_cube()`, whose **generated ISA** (the ISA, not the source) contains
`s_waitcnt lgkmcnt(0)` + `s_waitcnt_vscnt null, 0` + `s_barrier` +
`buffer_gl0_inv` — a full LDS drain, a full workgroup rendezvous, and an L1
invalidate (ASSESSED from spike 004's kernel dumps in
`spikes/004-gemm-root-cause/results/kernel_evidence.md`). The **source** at
`cubecl-llvm/src/amdgpu/synchronization.rs::lower_sync_cube` (v0.11.4 tag
`d092bd99`) contains: `fence(Release)` + `s_barrier` + `fence(Acquire)` —
NO explicit `s_waitcnt`, `s_waitcnt_vscnt`, or `buffer_gl0_inv` intrinsics
anywhere in v0.11.4's cubecl-llvm or cubecl-cpp. The waitcnt/vscnt/gl0_inv
sequence is LLVM codegen of the fences, as §1.3 hedges (L132-138). The
source and the ISA are different things the previous version of this spec
conflated.

**Main-branch delta (source-level):** 0.11.4's `lower_sync_cube` =
`fence(Release)` + `s_barrier` + `fence(Acquire)`. Main's `lower_sync_cube`
(at `027e0455e`, lines 73-77) is `shared_fence(Release)` + `s_barrier` +
`shared_fence(Acquire)`. The `shared_fence` (lines 42-52) emits a Release or
Acquire fence with `amdgpu-synchronize-as local` metadata — a local-scope
fence that orders only LDS, not global memory or L1. **That metadata is the
source-level delta between 0.11.4 and main.** The ISA-level delta (whether
main's ISA still emits `s_waitcnt lgkmcnt(0)` / `buffer_gl0_inv` or fewer
instructions) is unverified and must be measured by fence-counting the
generated ISA in slice 1 (§9), which already fence-counts.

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
prefetch global reads (`PGR2`), and `s_waitcnt` on slack counts — not full
drains. The RDNA3 ISA manual defines `s_waitcnt lgkmcnt(N)` as "wait until
at most N LGKM operations from this SIMD remain outstanding": `N = 0` is the
full drain, `N > 0` allows up to N operations to remain in flight (slack,
not a count of completions). rocBLAS uses slack N to keep the pipeline fed
while the consumer starts work — the wait bounds latency without draining the
pipe.

**The two fences per 16-deep K-step in spike 006's pure-CubeCL kernel**
deliver the kernel's results: 2 `s_barrier` + 2 `buffer_gl0_inv` + 5
`s_waitcnt` (2 of them `lgkmcnt(0)`) per K-step, against CubeK's 2
`s_barrier` + 2 `buffer_gl0_inv` per 32-deep K-step. The pure-CubeCL kernel
has vectorized LDS loads (`ds_load_b128`, zero `ds_load_u16`), 162 VGPR vs
CubeK's 256, and 44 K-loop instructions vs 1080 — and it is 1.6-1.9× slower
than CubeK. The fence is the cost.

**The fix is to give the AMD lowering a way to synchronize a stage boundary
without a full workgroup barrier.** The cubek sync families use
plane-partitioned loads and compute (VERIFIED: cubek's
`loading_planes_count` at `multi_level/components/global/base.rs:246`,
plane-partitioned compute at
`multi_level/components/stage/plane_partitioned.rs:30-37`, per-operand
`num_planes` at `multi_level/components/stage/mod.rs:163/178/193`). Compute
planes consume rhs tiles loaded by **other** planes, so every stage boundary
needs cross-plane visibility. `s_waitcnt`'s LGKM counter is per-SIMD (§11
open question 4, L1294-1302), so a per-unit wait cannot order another plane's
stores — only an `s_barrier` rendezvous (or an LDS handshake via mechanism
(A)) can provide cross-plane ordering.

<!-- STRIKE-BEGIN: the SyncPartialWait strategy form as the v1 path.
     AMENDED 2026-11-30 per the evidence that landed on main
     (spike 011 one-plane cube-sync lowering rule at 7ebf97113
     + spike 009/slice-3 paired timing). The v1 mechanism is a
     cubecl lowering rule, not a cubek strategy. The cubek
     SyncPartialWait strategy was never built. -->
**The landed v1 mechanism is the one-plane cube-sync lowering rule**
(spike 011, VERIFIED at branch `feat/one-plane-cube-sync` commit
`7ebf971139463ba9e5f497e8882f309ad9cf2d5f`, evidence on `main` at
`spikes/011-one-plane-cube-sync/` and
`spikes/009-cubecl-lds-wait/slice-3/`): in the AMDGPU/LLVM lowering,
`SyncScope::Cube` lowers as the plane form when the compiled cube's total
thread count fits in the compiled wave width
(`CubeDim::num_elems() <= plane_dim`). cubek is unchanged at `62e2c02f`.
The rule removes exactly one `s_waitcnt lgkmcnt(0)` per K-loop on the
shapes where it fires (the one-plane boundary controls); on all other
shapes the two builds are byte-identical. For a full description, see
§3.1 "Landed mechanism." The cubek `SyncPartialWait` strategy form is
the parked alternative (§3.1a).

The gfx1151 GFX6–11 barrier rule still holds: on multi-plane
configurations, the `Synchronous` strategy with full `s_barrier` is
required. The landed rule sidesteps this by keeping `s_barrier` only in
multi-plane cubes; one-plane cubes have no workgroup barrier at all.
**No grid cell is one-plane** (every cell of §6.1 and every reference
cell compiles to `cube_dim=(32,8,1)` — eight planes, 256 threads;
VERIFIED at `spikes/011-one-plane-cube-sync/correctness/README.md`).
The rule is inert on the grid; the paired timing on the one-plane
boundary controls is a null result (ratio spread 0.90–1.02, does not
resolve a speedup or a regression; VERIFIED at
`spikes/009-cubecl-lds-wait/slice-3/README.md` §8).

~~The mechanism is therefore the single-plane `SyncPartialWait` strategy
(configuration 2): a new cubek reader strategy that calls
`sync_lds_wait(vm_slack, lgkm_slack)` + `sync_plane()` at per-stage
boundaries and restricts `s_barrier` to ring-wrap boundaries only. The
selector chooses it when `device.features.lds_count_wait` is true AND
`num_planes == 1` for both operands. For multi-plane configurations
(`num_planes > 1`), the existing `Synchronous` strategy is the universal
fallback — the barrier must stay at every stage boundary for cross-plane
visibility, and on GFX6–11 a slack wait before `s_barrier` is illegal
(LLVM's AMDGPU execution-synchronization model states that "there cannot be
any outstanding memory operations before issuing the `s_barrier` instruction";
https://www.llvm.org/docs/AMDGPUExecutionSynchronization.html, read
2026-11-29). gfx1151 is GFX11.5 (LLVM AMDGPUUsage lists gfx1151 as
`amdgpu11.51`, GCN GFX11.5 / RDNA 3.5;
https://llvm.org/docs/AMDGPUUsage.html, read 2026-11-29); the full drain
before a workgroup barrier is mandatory, and the only way to avoid it is
to not have the barrier.~~

---

## 3. Candidate mechanisms

### 3.1 Mechanism (B): Sync fix — one-plane cube-sync lowering rule
**(Landed v1 mechanism)** ~~(Recommended PR mechanism)~~

(AMENDED 2026-11-30: The mechanism that landed is the cubecl
one-plane cube-sync lowering rule. The `sync_lds_wait` primitive was
also landed (§3.1 infra) but is not used by the v1 mechanism; the cubek
`SyncPartialWait` strategy is parked (§3.1a). The original §3.1 text
below the "cubek adoption" subsection described the SyncPartialWait
strategy form and is preserved struck for history.)

#### Summary

~~Add a counter-based wait primitive to the CubeCL frontend, IR and backends
that lets a kernel wait on the completion of exactly the LDS stores the
producer issued, without draining all LDS work and without a workgroup
rendezvous. The cubek `SyncPartialWait` strategy adopts the new primitive
when a single plane handles both fill and compute (`num_planes == 1` for
both operands); the existing `Synchronous` strategy is the universal
fallback for multi-plane configurations.~~

(AMENDED: Two things were built. **The `sync_lds_wait` primitive** landed
in cubecl fork branch `feat/amd-lds-count-wait` @ `feb32ba27` (VERIFIED
at `spikes/009-cubecl-lds-wait/slice-2/`, 11 paths changed in cubecl
only; no cubek change). **The one-plane cube-sync lowering rule** landed
in cubecl fork branch `feat/one-plane-cube-sync` @ `7ebf97113` (VERIFIED
at `spikes/011-one-plane-cube-sync/`, two commits: the rule commit
`a7cf92527` in `cubecl-llvm/src/shared/polyfill/synchronization.rs`
and the nested-call test commit `7ebf97113` in
`cubecl-llvm/src/amdgpu/offline_tests.rs`; cubek unchanged).
The v1 mechanism is the lowering rule; the primitive exists but is unused
by it. The cubek `SyncPartialWait` strategy was **not built**
(see §3.1a).)

#### API: frontend (`cubecl-core`)

(The `sync_lds_wait` primitive was built as specified below. VERIFIED at
`feat/amd-lds-count-wait` @ `feb32ba27`; evidence at
`spikes/009-cubecl-lds-wait/slice-2/`. It is **not** used by the landed
v1 mechanism; the v1 mechanism is a scope substitution in the lowering,
not a call-site change.)

A new freestanding function in `cubecl-core/src/frontend/synchronization.rs`
(alongside the existing `sync_cube`, `sync_plane`, etc.):

```rust
/// Wait until no more than the per-counter slack limits of LDS stores issued by
/// this unit before this call remain outstanding.  Does NOT rendezvous with
/// other units — this is a per-unit memory-ordering operation, not a barrier.
///
/// `vm_cnt` controls the VM counter (load/store): `s_waitcnt vmcnt(vm_cnt)`
/// waits until at most `vm_cnt` VM operations from this SIMD remain
/// outstanding.  `lgkm_cnt` controls the LGKM counter (LDS/GDS/message):
/// `s_waitcnt lgkmcnt(lgkm_cnt)` waits until at most `lgkm_cnt` LGKM
/// operations remain outstanding.  `0` means no slack — wait until all
/// outstanding ops of that class complete (full drain).  `count > 0` allows
/// up to `count` ops to remain in flight, which keeps the pipeline fed while
/// the consumer begins work on already-completed ops.  The compiler may emit a
/// no-op on backends that cannot count stores (e.g. CUDA without named
/// barriers).
///
/// # Safety
/// `count` is a slack bound: `s_waitcnt lgkmcnt(count)` waits until at most
/// `count` LGKM operations from this SIMD remain outstanding. `count = 0` is
/// the full drain — the only value that guarantees visibility of all LDS
/// stores this unit has issued. `count > 0` leaves up to `count` operations
/// outstanding (visibility of all stores is not guaranteed). Setting `count`
/// higher than the number of stores actually issued is legal (a no-op — the
/// wait is satisfied immediately); over-counting cannot deadlock.
#[cube]
pub fn sync_lds_wait(#[comptime] vm_cnt: u32, #[comptime] lgkm_cnt: u32) {
    intrinsic!(|scope| {
        scope.register(&LdsWaitOp::new(scope.ctx_mut(), vm_cnt, lgkm_cnt));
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
/// A per-unit wait on LDS store completion via slack-bound counts. No
/// rendezvous, valid in divergent control flow.
#[cube_op(name = "sync.lds_wait")]
#[result_ty(none)]
#[op_traits(CanMaterialize, HasSideEffects)]
pub struct LdsWaitOp {
    pub vm_count: IndexAttr,   // comptime u32
    pub lgkm_count: IndexAttr, // comptime u32
}
```

Memory effects: `MakeVisible` at `MemoryScope::Shared` — the wait makes LDS
writes from this unit visible to all lanes. No `MakeAvailable`, because this
is a consumer-side wait, not a producer-side release.

#### AMD lowering: `cubecl-llvm/src/amdgpu/synchronization.rs`

```rust
pub fn lower_lds_wait(scope: &Scope, vm_cnt: u32, lgkm_cnt: u32) {
    // Emit: s_waitcnt vmcnt(V) & lgkmcnt(L) where V = vm_cnt, L = lgkm_cnt
    // (slack values, not drain counts).
    // When a count is 0: full drain for that counter.
    // The intrinsic: llvm.amdgcn.s.waitcnt with both fields set.
    // Per the RDNA3 ISA manual (S_WAITCNT): VM_CNT/LGKM_CNT = N means "wait
    // until at most N operations from this SIMD remain outstanding."
    // N > 0 is a slack/pipe-depth bound, not a completion count.
}
```

The exact intrinsic is `llvm.amdgcn.s.waitcnt` with the `lgkmcnt` and `vmcnt`
fields set to the comptime counts. **ASSESSED** against the LLVM AMDGPU
backend as of LLVM 23.1 (intrinsic `int_amdgcn_s_waitcnt` at
`llvm/include/llvm/IR/IntrinsicsAMDGPU.td`, packed-i32 ImmArg, no return;
the packed `S_WAITCNT` immediate is simm16 (bits 0—15). The gfx11 layout, per
the LLVM encoder in `AMDGPUBaseInfo.cpp:65-98` (declared in the .h,
`encodeWaitcnt` defined at .cpp:1887), is: `expcnt[2:0]` (3 bits, shift 0),
`lgkmcnt[9:4]` (6 bits, shift 4), `vmcnt[15:10]` (6 bits, shift 10). `vscnt`
is the separate `s_waitcnt_vscnt` instruction on gfx11, not a field of
`S_WAITCNT`). The frontend takes a **comptime** `u32` to guarantee the count
is known at compile time and the lowering can encode it directly in the packed
`S_WAITCNT` immediate.

If `llvm.amdgcn.s.waitcnt` is not available (different LLVM build or
version), the fallback is inline assembly: `call void asm sideeffect
"s_waitcnt lgkmcnt($0)", "n"(i32 lgkm_cnt)` (vmcnt handled separately; each
count maps to its counter). The fallback is a last resort;
slice 2 must test which path the linked LLVM 23.1 actually exposes.

The comptime design is as follows:

```rust
#[cube]
pub fn sync_lds_wait(#[comptime] vm_cnt: u32, #[comptime] lgkm_cnt: u32) {
    intrinsic!(|scope| {
        scope.register(&LdsWaitOp::new(scope.ctx_mut(), vm_cnt, lgkm_cnt));
    })
}
```

When a count is `0`, emit `s_waitcnt <counter>(0)` (full drain — no slack).
When non-zero, emit `s_waitcnt <counter>(N)` — the slack value (at most N ops
remain outstanding; the wait is satisfied when the outstanding count drops to N).

**Per-backend lowering:**

- **AMD (LLVM):** `llvm.amdgcn.s.waitcnt` with `lgkmcnt(N)` (slack value, per
  `s_waitcnt` ISA semantics: wait until ≤ N LGKM ops from this SIMD remain
  outstanding). `lgkmcnt(0)` is the full drain. A staged copy may need both
  `vmcnt` and `lgkmcnt` waits: global loads → registers → LDS stores. The
  global loads complete first, then LDS stores make them visible to the
  consumer. For v1, fold both into one comptime tuple `(vm_cnt, lgkm_cnt)` —
  consumer specifies both slack windows. `vmcnt` likewise uses slack
  semantics: `vmcnt(V)` = wait until ≤ V VM ops remain outstanding.

- **CUDA (LLVM/NVPTX):** No-op. The C++ backend may map to a named barrier
  count if available, or no-op. Per specification: CUDA codegen is untouched
  unless the change is a shared abstraction with its own tests.

- **WGPU/Metal:** No-op. These backends have no exposed counter-based wait;
  the lowering maps to the coarsest safe primitive. This means `LdsWaitOp` is
  erased on non-AMD targets — the op's `MakeVisible(Shared)` memory effects
  are NOT ordered. **This is a correctness hazard for any future non-AMD use
  of this op.** The `lds_count_wait` feature gate prevents the op from being
  emitted on non-AMD targets; if the feature is ever set true on a non-AMD
  target, the lowering must emit a real fence/barrier-equivalent (e.g.
  `__threadfence_block()` on CUDA, `threadgroup_barrier(mem_flags::mem_threadgroup)`
  on Metal). For v1, the feature is AMD-only and this hazard is gated.

**Refined `sync_cube` on AMD:** The existing `lower_sync_cube` remains as the
`SyncScope::Cube` lowering — it is the fallback full-barrier path. The new
`sync_lds_wait` is an additional primitive, not a replacement. Kernels that
use `sync_cube()` still get the full barrier; kernels that can express their
pipelines with per-unit waits use `sync_lds_wait`.

<!-- STRIKE-BEGIN: §3.1 "cubek adoption (single-plane SyncPartialWait strategy)".
     AMENDED 2026-11-30: the SyncPartialWait strategy was not built. Its design
     is preserved below for reference and as the "parked alternative." The
     landed v1 mechanism is the one-plane cube-sync lowering rule described in
     the new subsection that follows. -->

#### ~~cubek adoption (single-plane `SyncPartialWait` strategy)~~

~~cubek's sync families use plane-partitioned loads and compute (VERIFIED at
the SHAs cited above). Compute planes consume rhs tiles loaded by **other**
planes, so every stage boundary needs cross-plane visibility. `s_waitcnt`'s
LGKM counter is per-SIMD (§11 open question 4), so a per-unit wait cannot
order another plane's stores. Only an `s_barrier` rendezvous or an LDS
handshake (mechanism (A)) can provide cross-plane ordering.~~

~~**For multi-plane configurations (`num_planes > 1`), the barrier must
stay at every stage boundary.** On GFX6–11 (no `BackOffBarrier`), LLVM's
AMDGPU execution-synchronization model states that "there cannot be any
outstanding memory operations before issuing the `s_barrier` instruction"
(https://www.llvm.org/docs/AMDGPUExecutionSynchronization.html, read
2026-11-29). A slack `lgkmcnt(N>0)` before `s_barrier` is illegal — the
full drain is mandatory. The existing `Synchronous` strategy is the correct
and required fallback for multi-plane; it ships unchanged.~~

~~**For single-plane configurations (`num_planes == 1`), the barrier can be
eliminated at per-stage boundaries.** When one plane handles both fill and
compute, no cross-plane ordering is needed — only the intra-wavefront
ordering `sync_plane()` provides, plus a per-unit wait to bound outstanding
stores to the slack value. `s_barrier` moves to ring-wrap boundaries only.~~

**Two adoption configurations:**

1. **Configuration 1 — fence-slimmed `sync_cube` (Struck).** This
   configuration proposed tightening the AMD lowering of `sync_cube` so
   that the Release fence uses a slack `lgkmcnt(N>0)` instead of the
   blanket `lgkmcnt(0)` that LLVM emits from `fence(Release)`, while
   keeping the `s_barrier` rendezvous. It is struck: on GFX6–11 (no
   `BackOffBarrier`), LLVM's AMDGPU execution-synchronization model states
   that "there cannot be any outstanding memory operations before issuing
   the `s_barrier` instruction. The waitcnts can independently be moved
   earlier, or removed entirely as long as the associated counter remains
   at zero before issuing the `s_barrier` instruction."
   (https://www.llvm.org/docs/AMDGPUExecutionSynchronization.html,
   read 2026-11-29). gfx1151 is GFX11.5 (LLVM AMDGPUUsage:
   https://llvm.org/docs/AMDGPUUsage.html, read 2026-11-29). A slack wait
   at the barrier is therefore illegal on this hardware whatever N is;
   the full drain before a workgroup barrier is mandatory. The only way to
   avoid it is to not have the barrier — configuration 2.

2. **Configuration 2 — one-plane cube-sync lowering rule (Landed).**
   ~~`SyncPartialWait` (v1 adoption path). A new cubek `SyncPartialWait`
   strategy that calls `sync_lds_wait(vm_slack, lgkm_slack)` +
   `sync_plane()` at per-stage boundaries instead of `sync_cube()`, with
   `s_barrier` only at ring-wrap boundaries. The selector chooses it when
   `device.features.lds_count_wait` is true AND `num_planes == 1` for both
   operands. The existing `Synchronous` strategy is unchanged and remains
   the universal fallback. **Gated:** correctness depends on the
   `num_planes == 1` check; measured before merge.~~
   (AMENDED: The landed mechanism is the one-plane cube-sync lowering rule
   — §3.1 "Landed mechanism." The cubek strategy form described above is
   the parked alternative — §3.1a.)

On GFX12 (split barrier / `BackOffBarrier`), a multi-plane path with slack
waits ahead of a split barrier becomes possible — a future M0.1 extension
with its own gate and measurement, out of scope for v1.

<!-- END-STRIKE: §3.1 "cubek adoption" -->

#### Landed mechanism: the one-plane cube-sync lowering rule

(AMENDED 2026-11-30 — this is the v1 mechanism that was built and measured.)

**Source and gate.** `cubecl-llvm/src/shared/polyfill/synchronization.rs`,
in the `SyncOp` lowering for `LlvmTarget::AmdGpu`: read the enclosing
function's `EntrypointAbi`, compare `CubeDim::num_elems()` with
`ctx.plane_dim()`, and lower as `lower_sync_plane` when the cube fits in
one plane. Otherwise keep `lower_sync_cube`. Two commits on cubecl fork
branch `feat/one-plane-cube-sync` @ `7ebf97113`, parent
`d520efeaee1788c7eee0a2f65ebc5f7e21294e6a`. cubek unchanged at
`62e2c02f`. VERIFIED at `spikes/011-one-plane-cube-sync/`; evidence on
`main` under `spikes/011-one-plane-cube-sync/isa/` (ISA dumps),
`spikes/011-one-plane-cube-sync/correctness/` (grid correctness), and
`spikes/009-cubecl-lds-wait/slice-3/` (paired timing).

The `sync_lds_wait` primitive from slice 2 (at `feat/amd-lds-count-wait`
@ `feb32ba27`, VERIFIED at `spikes/009-cubecl-lds-wait/slice-2/`) is
**not** used by this rule. The lowering change is a scope substitution;
the primitive remains landed and unused by the landed configuration.

**What the rule changes in the generated ISA.** On the one-plane
boundary controls (T16, T32, T16xK, T32xK, T8x2 — the shapes where the
selector picks a `(32,1,1)` cube), the rule removes exactly one
`s_waitcnt lgkmcnt(0)` per K-loop: the producer-side LDS drain between
the `ds_store` that stages the tile and the first `ds_load` that
consumes it. Nothing else changes: `s_barrier` remains 0 (LLVM already
elides the workgroup barrier for a single-wavefront workgroup),
`vmcnt(0)` remains 1, and the slack-wait counts are byte-identical
between builds. On every multi-plane shape (the 24 grid cells, the 6
encoder cells, and the T64/T48x2 controls), the two builds are
byte-identical — the rule is inert. VERIFIED at
`spikes/011-one-plane-cube-sync/isa/README.md`, decoded fence table.

**What the rule does NOT do.** It does not emit slack
`lgkmcnt(N>0)` waits at stage boundaries (the boundary keeps a full
`lgkmcnt(0)` plus the wavefront barrier). It does not move full drains
to ring-wrap boundaries only (the remaining `lgkmcnt(0)` waits are the
shared-memory completion waits of the existing plane lowering). It does
not change any barrier count on the grid (every grid cell is
multi-plane, so the rule is inert). VERIFIED at
`spikes/009-cubecl-lds-wait/slice-3/README.md` §6.

**No grid cell is one-plane.** Every grid cell (G01–G24) and every
encoder cell (S1/S2/S3 at batch 4 and 16) compiles to
`cube_dim=(32,8,1)` — 256 threads, 8 planes — so
`num_elems() <= plane_dim` is false and the rule never fires on the
spec grid. The only shapes where the rule fires are the five one-plane
boundary controls that cubek's existing `is_tiny` selector produces
(two of M,N,K ≤ 32). VERIFIED at
`spikes/011-one-plane-cube-sync/correctness/README.md`.

**Correctness.** The rule build produces finite, correctly-rounded
output on every shape, including the five one-plane controls where the
rule is exercised. RFE (per-row relative Frobenius error vs fp32
reference) is at the bf16 rounding level throughout: median
1.579e-3–1.871e-3 on the controls, 1.654e-3–1.663e-3 on the 24 grid
cells, 1.661e-3–1.662e-3 on the 6 encoder cells; worst p100 2.557e-3;
no NaN/Inf. VERIFIED at
`spikes/011-one-plane-cube-sync/correctness/README.md`.

**Paired timing.** The same-window paired measurement on the five
one-plane boundary controls is a null result: ratio spread 0.90–1.02
on medians, does not resolve a speedup or a regression. The kernel is
32 lanes and ~15–20 µs per launch; the spread is larger than the
one-instruction ISA delta. VERIFIED at
`spikes/009-cubecl-lds-wait/slice-3/README.md` §8.

#### Feature detection

New field in `DeviceProperties.features` (or `Plane` features):

```rust
/// The device can wait on a bounded count of LDS stores without a workgroup
/// barrier, through a per-unit wait instruction (AMD `s_waitcnt lgkmcnt(N)`,
/// CUDA named barriers, etc.).
pub lds_count_wait: bool,
```

Set to `true` by `restrict_features` when the GFX architecture family is GFX11
or newer (i.e., RDNA 3.x). The condition must be a gate on
`AMDArchitecture`, **not** a matrix-core whitelist (`AmdWmma::Rdna3`).
`s_waitcnt lgkmcnt(N)` applies to all LDS operations, not just matrix
operations; any kernel that writes to LDS can use it. The real gate in
`cubecl-ir/src/amd.rs` is:
`matches!(gfx.family(), AMDArchitecture::GFX11 | AMDArchitecture::GFX12)`.
CDNA 3 (gfx942) parses to the separate `AMDArchitecture::GFX94` variant and
will need an explicit arm once it is tested — it does not follow from a
GFX11 gate (gfx942 < gfx1100 numerically, and `AMDArchitecture` has no `Ord`).
GFX9/GFX10 (RDNA 1/2, CDNA 1/2, Vega) default to `false`.

**Open question:** does `s_waitcnt lgkmcnt(N)` work correctly on GFX9/GFX10
with the same semantics? ASSUMED: yes — `s_waitcnt` is present on all GCN/RDNA
architectures and `lgkmcnt` counts outstanding LDS + GDS + message operations.
The limitation is that on older architectures, `lgkmcnt` counts GDS traffic
too, so the count may not match the LDS-only count if GDS is used. For v1,
GFX11+ only, with CDNA3 to follow after testing.

#### Correctness and deadlock conditions

- `sync_lds_wait(vm_cnt, lgkm_cnt)` does **not** rendezvous with other units. It only
  orders this unit's own memory operations. It is safe in divergent control
  flow (unlike `s_barrier`, which deadlocks if not all units reach it).
- `vm_cnt` and `lgkm_cnt` are slack values: `s_waitcnt vmcnt(V) & lgkmcnt(L)`
  means "wait until at most V VM ops and at most L LGKM ops from this SIMD
  remain outstanding." Setting a higher count than the issued count is
  legal — the wait is satisfied immediately (no-op). Setting a lower count
  means some ops may not be visible. **Over-counting cannot deadlock.**
  (Per the RDNA3 ISA manual: LGKM_CNT is an at-most-N threshold, not a
  completion count.)
- The counts are `comptime` values, known at kernel-build time from the tile
  and stage layout.
- The `s_barrier` at every stage boundary handles cross-plane visibility.
  The `sync_lds_wait` primitive only orders this unit's ops — it cannot
  order another plane's stores.
- If the producer issues fewer stores (early exit, masked rows), the count
  must be adjusted. The trailing stage (the last partial K-step) needs a
  different count or falls back to `sync_cube()`.
- When `lgkm_cnt = 0`, the wait means "wait until 0 LGKM ops remain outstanding"
  — the full drain (`s_waitcnt lgkmcnt(0)`). This is the safe fallback.

#### ~~Sequence in a staged kernel (v1 `SyncPartialWait` strategy, single-plane)~~

~~```
// Stage N: producer fills slot s
global_loads -> vm_cnt vectors   // N global loads into registers
reg -> LDS stores -> lgkm_cnt    // M LDS stores

// Per-stage boundary (single-plane, no cross-plane ordering needed):
sync_lds_wait(vm_slack, lgkm_slack)  // per-unit slack wait: bound outstanding
                                     // counts to V, L (not full drain to 0)
sync_plane()                          // intra-wavefront fence

// Consumer computes on slot s (reads from LDS, issues WMMA)
// Producer fills slot s+1 concurrently
...

// Ring-wrap boundary (every 2 stages with double-buffering):
s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
s_waitcnt_vscnt null, 0                   // drain vector stores (LLVM GFX6-11
                                          // barrier sequence)
s_barrier                                 // workgroup rendezvous
```

~~In the single-plane `SyncPartialWait` strategy, per-stage boundaries use
`sync_lds_wait(vm_slack, lgkm_slack)` + `sync_plane()` to order
intra-wavefront memory while keeping the pipeline fed with slack waits.
In cubek a plane maps to exactly one wavefront: cubek uses
`client.properties().hardware.plane_size_max` as `plane_dim` (VERIFIED at
`crates/cubek-matmul/src/multi_level/routine.rs:55` and `launch.rs:91`;
`CubeDim::new_2d(plane_dim, num_planes)` at `cube_dim_resource.rs:46`
produces a workgroup of `num_planes` wavefronts). When `num_planes == 1`
the workgroup is a single wavefront, so `sync_plane()` — a wavefront-scoped
shared fence + wave barrier — provides full workgroup ordering. This is
sufficient for a single-plane dataflow. The full `lgkmcnt(0)` drain
and `s_barrier` rendezvous are deferred to ring-wrap boundaries only. This
is the v1 adoption path, gated on `num_planes == 1` for both operands.~~

~~For multi-plane configurations, the existing `Synchronous` strategy calls
`sync_cube()` at every stage boundary as before — the barrier must stay
everywhere, and on GFX6–11 a slack wait before it is illegal.~~

(AMENDED 2026-11-30: The `SyncPartialWait` strategy described above was
not built. The landed one-plane rule is the actual v1 mechanism. The
sequence above is preserved as the design for the parked alternative.)

#### What this mechanism does NOT change

(AMENDED: applies to both the landed rule and the parked strategy.)

- **The ring depth:** cubek's `num_stages()` still returns `(2, 2)`. The
  hardware has only two LDS slots to alternate between. A deeper ring is a
  separate change (the old roadmap's "rung 4") and is not part of this PR.
- **The global load width:** the existing 128-bit global loads are unchanged.
- **The LDS load width:** the existing fragment-load lowering is unchanged
  (already vectorized on main, per spike 006).
- **CUDA, WGPU, Metal codegen:** the lowering change is confined to the
  AMDGPU arm. The existing `sync_cube` lowering for those targets is
  untouched.
- **cubek strategy set:** no new strategy was added. The existing
  `Strategy::Auto` selector is used as-is.

#### Expected throughput improvement

~~Spike 006 measured the cost of the fence directly: a kernel with 44 K-loop
instructions and vectorized LDS loads is 1.6-1.9× slower than CubeK's 1080
instructions, because it pays 2 barriers per 16-deep K-step vs CubeK's 1 per
32. The `SyncPartialWait` strategy eliminates `s_barrier` at per-stage
boundaries, leaving only the ring-wrap barrier. Instead, per-stage
boundaries use `sync_lds_wait(vm_slack, lgkm_slack)` — a per-unit slack wait
that does not rendezvous, keeping the pipeline fed while bounding
outstanding counts to the configured slack.

ASSESSED (not measured on main): the overhead of a full `s_barrier` on RDNA 3
with 128-thread workgroups is ~40-60 cycles. Two per K-step at ~32 K-steps
per GEMM is ~2500-3800 cycles overhead on a ~100K-cycle kernel — 2.5-3.8%.
That is the direct rendezvous cost eliminated by moving to ring-wrap only.
The serialization cost, where the producer's global loads must complete and
`lgkmcnt(0)` must drain before `s_barrier` can proceed, is also removed at
per-stage boundaries: the slack-wait `sync_lds_wait(V>0, L>0)` allows the
consumer to start as soon as enough stores complete to drop the outstanding
count to the slack, and the producer can continue to the next stage while
the consumer computes. The actual improvement will be measured on the
benchmark grid (§6).~~

(AMENDED 2026-11-30: The landed rule removes exactly one
`s_waitcnt lgkmcnt(0)` per K-loop on the one-plane boundary controls.
The paired same-session measurement is a null result: ratio spread
0.90–1.02 on medians, does not resolve a speedup or a regression. The
kernel is ~15–20 µs per launch; the spread is larger than the
one-instruction ISA delta. No throughput improvement is claimed.
VERIFIED at `spikes/009-cubecl-lds-wait/slice-3/README.md` §8.)

The landed rule does not help the spec grid: every grid cell is
multi-plane and the rule is inert there. The throughput gap between
cubek `matmul_auto` and rocBLAS on the grid was measured in the
configuration sweep (slice 4) — see §12.1.

---

### 3.1a Parked: the SyncPartialWait cubek strategy

(AMENDED 2026-11-30: The cubek `SyncPartialWait` strategy described in
the original §3.1 "cubek adoption" was not built. It remains a described
design alternative. The `sync_lds_wait` primitive it depends on was built
and landed (cubecl fork @ `feb32ba27`), but no cubek strategy calls it.)

The strategy would replace `sync_cube()` at per-stage boundaries with
`sync_lds_wait(vm_slack, lgkm_slack)` + `sync_plane()`, moving
`s_barrier` to ring-wrap boundaries only, and gate on
`num_planes == 1`. It was not built because no grid cell is one-plane:
the selector never takes the `selection_tiny` path on grid shapes, so a
single-plane strategy would be inert on the spec grid just as the
lowering rule is. The strategy form is parked; if a future shape or a
cubek selector change produces one-plane configurations on the grid, the
strategy can be built and measured against the lowering rule.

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
     already issued (they follow the loads in program order). The LGKM drain
     happens at `arrive_and_wait`, NOT here — the arriver must drain its own
     LDS stores before signaling completion (arrive-side ordering requirement).

4. **`barrier.arrive_and_wait()`** — atomically increment the LDS counter
   and wait until the phase flips (all `CUBE_DIM` arrivals have landed).
   Expands to `ArriveAndWaitOp`.
   - **AMD lowering:**
     - `s_waitcnt lgkmcnt(0)` — drain all outstanding LDS stores from this
       unit BEFORE incrementing the counter. This ensures the arriver's
       `ds_write` stores (from `copy_async`) are visible in LDS before the
       counter signals the waiter. Without this drain, the arriver could flip
       the phase while its stores are still in flight; the waiter would read
       stale data.
     - `ds_add_rtn_u64` (or two `ds_add_rtn_u32` for high/low) on the
       LDS counter, adding 1. The return value is the count before this
       arrival. **Hazard:** `ds_add_rtn_u64` is a single atomic on gfx11;
       the two-`ds_add_rtn_u32` split carries a carry hazard across the
       32-bit boundary. Use the native 64-bit atomic when available; the
       split is a fallback with a documented carry-race annotation.
     - Spin-wait: loop reading the counter until it reaches `CUBE_DIM`
       (or a multiple of it, for the phase). The spin uses `s_sleep` or
       a yield to avoid hogging the SIMD.
     - **After the spin, the waiter must order its post-spin LDS reads:**
       `s_waitcnt lgkmcnt(0)` or an acquire fence before reading the data
       the arrivers wrote. Without this, the waiter could observe the flipped
       counter but still read stale LDS data from an arriver whose stores
       haven't drained.
     - `sync_plane()` — wavefront-wide fence so all lanes of the plane
       see the counter update.
     - **Phase-bit toggle and reset:** the counter uses a 64-bit value: bits
       0..62 hold the arrival count, bit 63 is the phase bit. Each arrive
       adds 1 to bits 0..62 (not touching bit 63). When the count reaches
       `CUBE_DIM`, the **last arriver** (the one whose `ds_add` returned
       `CUBE_DIM - 1`) toggles bit 63 (`ds_xor_b64` on bit 63) and resets
       the low bits (`ds_write` of 0 to the low 32 bits). The last-arriver
       reset is gated: only the lane whose return value equals `CUBE_DIM - 1`
       does the toggle+reset; other lanes skip it.
     - **Reset race:** if a new arriver from the NEXT round reaches the
       counter before the last arriver from the current round has reset it,
       the new arriver reads a stale high count and may deadlock. The
       protocol must guarantee all arrivals for the current round are issued
       before any arrival for the next round — typically by gating the next
       round's arrive on seeing the phase flip. This is a standard
       split-counter protocol; the implementation must document the
       round-gating condition.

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

**Selection rule:** ~~prefer (A) if it beats (B) on the benchmark grid;
otherwise (B). Both may land. The spec specifies (B) as the PR and (A) as
follow-up, gated on (B) landing and (A) showing a throughput improvement
over (B) on the benchmark grid.~~

(AMENDED 2026-11-30: (B) as described — the cubek `SyncPartialWait`
strategy with slack waits — was not built and not measured. (B)'s actual
landing is the one-plane lowering rule (§3.1 "Landed mechanism"), which
is inert on the grid. The next-mechanism decision is re-framed in §12
based on the grid sweep evidence.)

#### What (A) would need to prove before it becomes the PR

~~A prototype of the barrier emulation (InitOp, CopyAsyncOp, CommitCopyAsyncOp,
ArriveAndWaitOp lowering for AMDGPU) measured against (B) on the generic
shape grid (§6). If the async families with emulated barriers beat (B)'s
per-stage `sync_lds_wait` by ≥ 5% median across the grid and no cell
regresses by more than 3%, (A) replaces (B) as the PR mechanism. Otherwise,
(A) stays as the documented follow-up and the PR delivers (B).~~

(AMENDED 2026-11-30: (A) must beat the best launchable explicit cubek
configuration on the grid — see §12.1 for the established baseline.)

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

<!-- AMENDED 2026-11-30: The implementation described in the original §4 was
     for the cubek SyncPartialWait strategy. What was actually built is
     annotated below. The `sync_lds_wait` primitive (crate-by-crate changes
     in cubecl) was built as described in §4.1 for cubecl-core/IR/LLVM/HIP;
     the cubek adoption (§4.1 "cubek") was NOT built. -->

### 4.1 Crate-by-crate changes

(AMENDED: The `cubecl-core`, `cubecl-ir`, `cubecl-llvm`, and `cubecl-hip`
changes were built — VERIFIED at `feat/amd-lds-count-wait` @ `feb32ba27`,
evidence at `spikes/009-cubecl-lds-wait/slice-2/`. The `cubek` adoption
was NOT built. The one-plane lowering rule was built separately in a
second fork branch `feat/one-plane-cube-sync` @ `7ebf97113`, touching
only `cubecl-llvm/src/shared/polyfill/synchronization.rs`.)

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
  for `GpuTarget::AmdGpu { matrix }`, set `props.features.lds_count_wait = true`
  when the GFX architecture family is GFX11 or GFX12. The condition is
  `matches!(gfx.family(), AMDArchitecture::GFX11 | AMDArchitecture::GFX12)`.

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
  HIP `__builtin_amdgcn_s_waitcnt(unsigned int simm16)` call. Deferred.

#### ~~`cubek` (reader strategy adoption)~~

~~- **New file:** `crates/cubek-matmul/src/multi_level/components/global/read/strategy/sync_partial_wait.rs`.
  Implements `SyncStrategy` with the full v1 `SyncPartialWait` mechanism:
  per-stage `sync_lds_wait(vm_cnt, lgkm_cnt)` + `sync_plane()`, with
  `s_barrier` at ring-wrap boundaries only. The wait counts are derived
  from the stage configuration (tile layout, vector sizes).~~
~~- **Selector change:** in the multi-level strategy selector, add the new
  strategy to the candidate list when `device.features.lds_count_wait` is
  true AND the pipeline configuration uses a single plane
  (`num_planes == 1` for both operands). Fall back to `Synchronous`
  otherwise.~~
~~- **Feature gate:** `validate_partial_wait` function that checks
  `features.lds_count_wait` AND the per-operand plane counts
  (`num_planes == 1`), returning `InvalidConfigError` if either
  condition fails. Similar to `validate_async_barrier` at `base.rs:76`.~~

(AMENDED: NOT BUILT. cubek is unchanged at `62e2c02f` in both fork
branches. The one-plane condition is reached through cubek's existing
`is_tiny` selector, not a new strategy. See §3.1a.)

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

### 4.2 Feature detection: GFX11 first, CDNA3 to follow

The architecture gate in `lowered_features.rs`:

```rust
// Pseudo-code — gate on AMDArchitecture, not matrix core
fn amdgpu_supports_lds_count_wait(gfx: &GfxArch) -> bool {
    matches!(gfx.family(), AMDArchitecture::GFX11 | AMDArchitecture::GFX12)
    // CDNA 3 (gfx942 → GFX94) needs a separate arm once tested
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

~~The cubek test suite (`cargo test -p cubek-matmul`) must pass. The new
`sync_partial_wait` strategy should be exercised by existing parametrized
matmul tests when the device supports `lds_count_wait` and the pipeline
uses a single plane (`num_planes == 1` for both operands). On AMD hardware,
the strategy should produce correct results (RFE at bf16 rounding level)
for the test shapes.~~

(AMENDED: No new strategy was added. cubek's existing test suite was
not run against the fork — the headless container has no WGPU adapter.
The one-plane lowering rule was tested through cubek's matmul tests
compiled against the rule build: the suite compiled but did not execute.
VERIFIED at `spikes/011-one-plane-cube-sync/correctness/README.md`.)

### 5.4 Fence-count verification

~~For at least one cubek strategy using the new primitive, dump the generated
ISA (`CUBECL_DEBUG_PLIRON`) and count:~~
~~- `s_barrier` per K-loop iteration: for the single-plane `SyncPartialWait`
  strategy, must be **absent at per-stage boundaries** and present **only
  at ring-wrap boundaries** (every 2 stages with double-buffering).~~
~~- `s_waitcnt lgkmcnt(N)` with `N > 0` (slack, not full drain) per K-loop
  iteration — present at per-stage boundaries (`sync_lds_wait`).~~
~~- `s_waitcnt lgkmcnt(0)` (full drains) per K-loop iteration — present only
  ahead of ring-wrap `s_barrier` (fewer than in `Synchronous`, which issues
  them at every stage boundary).~~
~~- The counts must show fewer full drains than `Synchronous` on the same shape.~~

~~The counts go into the benchmark evidence.~~

(AMENDED 2026-11-30: The fence-count verification was performed on the
landed one-plane lowering rule, not the SyncPartialWait strategy.
VERIFIED at `spikes/011-one-plane-cube-sync/isa/README.md`. Key results:

- On one-plane boundary controls: one `s_waitcnt lgkmcnt(0)` removed per
  K-loop. `s_barrier` stays 0 (LLVM already elides it for single-wavefront
  workgroups). Slack-wait counts unchanged. The rule does NOT emit slack
  `lgkmcnt(N>0)` at stage boundaries.
- On multi-plane shapes (all grid/encoder cells): byte-identical.
- Placement against the original §6.3(4) spec: `s_barrier` only at
  ring-wrap — holds vacuously (no ring-wrap case). Nonzero slack waits at
  stage boundaries — present from LLVM scheduling, not from the rule.
  Full drains only ahead of `s_barrier` — does not hold; remaining
  `lgkmcnt(0)` waits are the plane lowering's completion waits.
  No `s_barrier` preceded by nonzero slack — holds (vacuously for
  one-plane, by measurement for multi-plane).)

---

## 6. Benchmark grid and acceptance

### 6.1 Generic shape grid

(AMENDED 2026-11-30: The grid was regenerated by a committed script and
the sweep ran against it. The 24 cells printed below match the committed
grid. The "provisional" disclaimer is withdrawn; the grid is committed.)

The grid covers square, tall-skinny and deep-K problems at batch 1, 4 and 16
in bf16 and fp16. ~~The full Cartesian product over the shape ranges below
would be 4 × 4 × 4 × 3 × 2 = 384 cells. The 24 cells printed below are
a provisional curated selection — they were hand-chosen to cover diverse
(M, N, K, batch, dtype) combinations with M cycling 512→1536→4096→8192
every 4 rows and dtypes blocked bf16 (G01-G12) / fp16 (G13-G24). The
previous "seed 42 random.sample" determinism claim is withdrawn: it was
not reproducible against any standard sampling procedure and the printed
cells are structurally sorted, not random. **A committed cell-generation
script in slice 1 must regenerate the 24 cells and replace this table.**
The printed table is provisional until then (deviation 1).~~

```
M  ∈ {512, 1536, 4096, 8192}
N  ∈ {512, 1280, 4096, 5120}
K  ∈ {512, 1280, 4096, 5120}
Batch ∈ {1, 4, 16}
Dtype ∈ {bf16, fp16}
```

~~Provisional~~ Grid (24 cells~~, to be regenerated by a committed script in slice 1~~):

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

(AMENDED 2026-11-30: The acceptance criteria below were written for the
cubek `SyncPartialWait` strategy with slack waits — a mechanism that was
not built. The actual acceptance measured is the M0.1 verdict that
follows.)

~~1. **Median improvement (speedup convention):** patched-fork vs unpatched-fork
   median throughput ratio across all 24 grid cells + 5 reference cells must
   be > 1.0, where `ratio_i = throughput_candidate_i / throughput_baseline_i`.
   (i.e., the patched fork is faster on median).~~

~~2. **No cell regression > 3%:** min(ratio_i) for the worst cell must be
   ≥ 0.97 (i.e., no cell is more than 3% slower). The throughput ratio uses
   the same convention as (1): ratio < 1.0 means regression. Every cell must
   have ratio ≥ 0.97.~~

~~3. **Numerics:** `RFE_candidate <= 2 × RFE_baseline` on every cell. No
   NaN/Inf in any output element.~~

~~4. **Fence/wait counts:** the generated ISA for the single-plane
   `SyncPartialWait` strategy must show:~~
   ~~- `s_barrier` count per K-loop iteration: **absent at per-stage
     boundaries,** present only at ring-wrap boundaries. The barrier is
     eliminated at stage boundaries because `num_planes == 1` removes the
     cross-plane ordering requirement; intra-wavefront ordering is
     provided by `sync_plane()`.~~
   ~~- `s_waitcnt lgkmcnt(N)` with `N > 0` (slack, not full drain) and
     `s_waitcnt vmcnt(V)` with `V > 0` present at per-stage boundaries
     (`sync_lds_wait(vm_slack, lgkm_slack)`), with the derivation from
     the tile/stage layout shown in the evidence.~~
   ~~- `s_waitcnt lgkmcnt(0)` / `vmcnt(0)` / `s_waitcnt_vscnt null, 0` full
        drains present only ahead of ring-wrap `s_barrier`.~~
   ~~- Fewer full drains than `Synchronous` on the same shape.~~

~~5. **CUDA/WGPU/Metal non-regression:** `cargo test --workspace` passes on
   the fork. No code changes in CUDA/WGPU/Metal lowering paths beyond the
   shared no-op dispatch.~~

~~6. **Feature gate correct:** `lds_count_wait` is `true` on gfx1151, `false`
   on CPU/CUDA/WGPU backends.~~

#### M0.1 verdict (AMENDED 2026-11-30)

**The acceptance criteria as written are not applicable** — they were
written for a mechanism (cubek `SyncPartialWait` with slack waits) that
was not built. The following is the verdict for what was actually built
and measured.

**Mechanism (B) — one-plane cube-sync lowering rule:**

- **Throughput improvement on the spec grid: NOT MET.** The rule is inert
  on every grid cell (all 24 cells and all 6 encoder cells compile to
  eight planes). The paired timing on the one-plane boundary controls is
  a null result — no speedup or regression resolved.
- **Correctness: MET.** The rule build produces finite, correctly-rounded
  output on every shape, including the five one-plane controls where the
  rule is exercised. RFE is at the bf16 rounding level throughout.
- **Non-regression for multi-plane: MET.** The multi-plane kernels are
  byte-identical between builds.
- **Fence/wait counts: PARTIAL.** One fewer `lgkmcnt(0)` per K-loop on
  the one-plane controls, but no slack waits emitted; the spec's
  `lgkmcnt(N>0)` requirement was for the SyncPartialWait strategy, not
  for this rule.
- **`lds_count_wait` feature: BUILT, UNUSED.** The primitive exists in
  the fork; the v1 mechanism does not use it.
- **CUDA/WGPU/Metal: NOT MEASURED.** The change is confined to the AMDGPU
  arm; non-AMD backends were not tested.

**Overall: the one-plane cube-sync lowering rule is correct and inert on
the spec grid. It does not close the performance gap between cubek and
rocBLAS.** The gap quantification is the configuration sweep (§12.1).

---

## 7. PR plan

~~### 7.1 Branch and fork~~

~~- **Fork:** `github.com/donicrosby/cubecl` (exists as full mirror).~~
~~- **Branch from:** upstream `main` @ `027e0455e` (or the then-current tip).~~
~~- **Branch name:** `feat/amd-lds-count-wait` (conventional commit prefix).~~
~~- **Commits:** at least three, each a conventional commit with a body
  explaining the change:~~
  ~~1. `feat(ir): add LdsWaitOp to synchronization dialect`~~
  ~~2. `feat(llvm): lower LdsWaitOp to s_waitcnt on AMDGPU`~~
  ~~3. `feat(hip): register lds_count_wait feature for GFX11+`~~
  ~~4. `feat(cubek): add SyncPartialWait strategy for AMD partial waits`~~
  ~~5. `test: add HIP runtime tests for LdsWaitOp`~~

(AMENDED 2026-11-30: No PR was opened. The `sync_lds_wait` primitive
branch `feat/amd-lds-count-wait` exists locally in the fork at
`feb32ba27` with 7 commits; the one-plane rule branch
`feat/one-plane-cube-sync` exists locally at `7ebf97113` with 2 commits.
Neither is pushed. cubek has no fork branch — it is unchanged at
upstream `62e2c02f`. The fork has zero remotes; nothing was pushed.
VERIFIED against the fork state at `7ebf97113` and the gate re-run.)

~~### 7.2 PR body (template)~~

(Struck — the PR was never written. The template below is preserved for
reference if the mechanism is ever proposed upstream.)

~~### 7.3 Owner's go~~

~~Before opening the PR upstream: the owner reviews the benchmark results
(§6), the fence-count evidence, and the PR body. The PR is opened only
after the owner's explicit go. The fork is public, so every pushed commit
is published at push time: `tools/check-public-surface.sh external` (and the
pre-push hook) runs before each push, and the PR body passes
`tools/check-public-surface.sh external --files` before it is shown to the
owner.~~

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

(AMENDED 2026-11-30: The cubek fork branch `feat/amd-lds-count-wait` was
never created; cubek is unchanged at upstream `62e2c02f`. The cubecl
`feat/amd-lds-count-wait` branch exists at `feb32ba27` and is the
operative override.)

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

1. **`sync_cube` lowering changed.** 0.11.4's `lower_sync_cube` =
   `fence(Release)` + `s_barrier` + `fence(Acquire)`. Main's
   `lower_sync_cube` = `shared_fence(Release)` + `s_barrier` +
   `shared_fence(Acquire)`. The `shared_fence` emits the same LLVM `fence`
   instruction but adds `amdgpu-synchronize-as local` metadata — that
   metadata is the source-level delta. The old explicit `s_waitcnt` /
   `s_waitcnt_vscnt` / `buffer_gl0_inv` intrinsics never existed in the
   0.11.4 source; they were LLVM codegen of the fences. The ISA-level delta
   between 0.11.4 and main is unverified and must be measured (slice 1
   fence-counts). Harnesses that parse the generated ISA for fence counts
   must expect potentially different counts per LLVM version.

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

(AMENDED 2026-11-30: Actual outcomes annotated below. Slice 1 was not
executed — the map was written from source and incorporated directly.
Slice 2 built the `sync_lds_wait` primitive. Slice 3 was re-scoped
from the cubek SyncPartialWait strategy to the one-plane lowering rule.
Slice 4 was the configuration sweep — §12.1. Slice 5 was not executed
— no PR was created.)

| # | Slice | Estimate | Description | Outcome |
|---|-------|----------|-------------|---------|
| 1 | Map and reproduce | 2 days | Clone the fork, build for gfx1151, reproduce spike 001 numbers on main. Verify that main's `sync_cube` lowering is lighter than 0.11.4's (fence-count the generated ISA). Write the current-state section of this spec if gaps remain. Confirm API drift between 0.11.4 and main by diffing the harness's `Cargo.toml` dependencies against main's crate APIs. | **Not executed.** §1 written from source; spike 001 not re-run on main. |
| 2 | Prototype (B): `LdsWaitOp` in cubecl | 5 days | Add `LdsWaitOp` to `cubecl-ir`, AMD lowering in `cubecl-llvm`, feature registration, a `#[cube]` test kernel that exercises the new op on gfx1151. Verify the generated ISA contains `s_waitcnt lgkmcnt(N)` with the expected count. | **Built.** VERIFIED at `spikes/009-cubecl-lds-wait/slice-2/`. 7 commits, 11 paths in cubecl only, `feat/amd-lds-count-wait` @ `feb32ba27`. |
| ~~3~~ | ~~Prototype (B): cubek adoption~~ | ~~3 days~~ | ~~Add `SyncPartialWait` strategy to cubek, wire it into the selector behind `lds_count_wait` AND `num_planes == 1` for both operands. Run correctness tests on gfx1151 (RFE at bf16 rounding level on encoder shapes). Dump ISA and verify fence counts.~~ | **Not executed.** Re-scoped to the one-plane cube-sync lowering rule (`spikes/011-one-plane-cube-sync/`, 2 commits, cubecl only, cubek unchanged). |
| 4 | Grid benchmark | 2 days | Run the grid (§6) against the unpatched fork and the patched fork, interleaved with rocBLAS in the same window, with co-tenant snapshots. Verify all acceptance criteria. Record fence counts for at least one kernel. | **Executed as the configuration sweep.** cubek `matmul_auto` vs best launchable explicit configuration vs rocBLAS, 29 cells (24 grid + 5 reference). See §12.1. |
| 5 | Finalize and PR prep | 2 days | Clean up commits (rebase, squash fixups, conventional messages), run `cargo test --workspace`, write PR body with evidence. If (B) passes all acceptance criteria, present to owner for go/no-go before opening the PR upstream. If (B) fails a criterion, report the failing cell(s) and the measured gap. | **Not executed.** No PR was created; the fork was not pushed. The mechanism is correct but does not improve throughput on the grid. |

**Optional follow-up slices (not part of M0.1):**

| # | Slice | Estimate | Description |
|---|-------|----------|-------------|
| A1 | Prototype (A): barrier emulation | 8 days | Implement the LDS counter, atomic arrive, phase-bit spin-wait, `CopyAsyncOp` lowering, and hook up `OpaqueType::Barrier` registration for AMD. Measure against (B) on the grid. |
| A2 | Ring-depth support | 5 days | Increase `num_stages()` to 3-4, plumb the ring depth through cubek's pipeline and the sync lowering. |

---

## 10. Risks and mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| The main-branch `sync_cube` is already lighter and (B) does not improve throughput beyond what main already gives | Medium | Medium — M0.1 does not close the gate alone | ~~The grid benchmark measures against the unpatched fork, not 0.11.4. If main's improvement is already substantial, (B) still ships as a correctness/expressiveness primitive and the gate may close on main alone.~~ (CONFIRMED: the landed rule is inert on the grid. The gate is not closed.) |
| `s_waitcnt lgkmcnt(N)` with non-zero N does not work as expected on gfx1151 (LLVM ignores the count or the hardware hangs) | Low | High | Slice 2 tests this first, before cubek adoption. If it fails, fall back to mechanism (A) or a different primitive. |
| The cubek `SyncPartialWait` strategy is slower than `Synchronous` due to missed optimization (compiler does not reorder loads/stores correctly across the per-unit wait) | Low | Medium | ~~The benchmark measures it. If slower, the selector falls back to `Synchronous` and the PR still ships the primitive (it remains available for hand-written kernels).~~ (NOT MEASURED — the strategy was not built.) |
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
   ~~The `SyncPartialWait` strategy lives in cubek because it is a reader
   strategy, not a lowering concern. The cubecl PR ships the primitive; a
   separate cubek PR (or the same fork's cubek branch) ships the strategy.
   The benchmark measures both together.~~
   (RESOLVED: No cubek change was needed. The v1 mechanism is a cubecl
   lowering rule; cubek is unchanged.)

4. **Does `s_waitcnt` wait for stores from ALL lanes or just this lane?**
   RESEARCH NEEDED. The AMD documentation says `lgkmcnt` counts outstanding
   LDS operations from this SIMD. If stores from other lanes of the same
   wavefront are counted separately, a per-unit wait may not see another
   lane's stores. The `sync_plane()` (wavefront barrier) before the wait
   would order intra-wavefront stores. For cross-wavefront visibility, a
   full `s_barrier` is still needed. (AMENDED 2026-11-30: The "gated
   single-plane config" described here is the unbuilt `SyncPartialWait`
   strategy (§3.1a). The reasoning about `s_barrier` for cross-wavefront
   visibility still holds; the strategy form was never measured.)

---

## Sources cited

- cubecl main: `tracel-ai/cubecl` @ `027e0455ec362bd49d9d02ee5998968b7db11e84`
- cubecl v0.11.4: `tracel-ai/cubecl` tag `v0.11.4` = `d092bd99`
  (both sourced and verified from the same clone; the main checkout is at
  the SHA above, and the v0.11.4 tag is reachable from it)
- cubek main: `tracel-ai/cubek` @ `62e2c02f`
- Spike 001: `spikes/001-gemm-parity/README.md` and `RESULTS.md` on `main`
- Spike 004: `spikes/004-gemm-root-cause/README.md` at the repository pin,
  VALIDATED
- Spike 005: `spikes/005-gemm-pipeline-fork/README.md` at the repository pin,
  INVALIDATED
- Spike 005a: `spikes/005a-hip-backend-compare/README.md` at the repository pin,
  INVALIDATED
- Spike 006: `spikes/006-cubecl-gemm/README.md` at the repository pin,
  INVALIDATED
- Roadmap re-plan: `notes/roadmap-replan.md` on `main`, decision 1
- Charter: `README.md` lines 3, 37-46, 50-54
- LLVM AMDGPUUsage: `https://llvm.org/docs/AMDGPUUsage.html`, read 2026-11-29
  (gfx1151 → `amdgpu11.51`, GCN GFX11.5 / RDNA 3.5)
- LLVM AMDGPU execution synchronization:
  `https://www.llvm.org/docs/AMDGPUExecutionSynchronization.html`, read
  2026-11-29 (Barriers only synchronize execution, GFX6-11 no BackOffBarrier
  requires full drain before `s_barrier`)
- Spike 009/slice-2: `spikes/009-cubecl-lds-wait/slice-2/README.md` on `main`
  (VERIFIED: `sync_lds_wait` primitive built at `feat/amd-lds-count-wait`
  @ `feb32ba27`)
- Spike 009/slice-3: `spikes/009-cubecl-lds-wait/slice-3/README.md` on `main`
  (VERIFIED: one-plane lowering rule paired timing and ISA)
- Spike 011: `spikes/011-one-plane-cube-sync/README.md` on `main`, PARTIAL
  (one-plane cube-sync lowering rule; read at the repository pin)
- Spike 011/isa: `spikes/011-one-plane-cube-sync/isa/README.md` on `main`
  (VERIFIED: fence table, byte-identical multi-plane control)
- Spike 011/correctness: `spikes/011-one-plane-cube-sync/correctness/README.md`
  on `main` (VERIFIED: no grid cell is one-plane, correctness on boundary controls)
- Configuration sweep (slice 4): `spikes/009-cubecl-lds-wait/slice-4/README.md`
  (VERIFIED against the sweep README and `results/results.json` at the repository pin; classification
  28 selection / 0 mechanism / 1 parity)

---

## Declared deviations

1. ~~**The benchmark grid cells are provisional.** The 24 cells printed in §6.1
   are a curated hand-selection, not the "seed 42 random.sample" previously
   claimed. A committed cell-generation script in slice 1 must regenerate the
   24 cells and replace the table. The printed table is provisional until
   then.~~ (RESOLVED: the grid was committed and the sweep ran against it.
   The cells printed in §6.1 are the committed grid.)

2. **The cubek strategy file paths are source-read from main @ `62e2c02f`
   and may shift slightly when the fork is cut.** The coder verifies paths
   in slice 1.

3. **The `s_waitcnt lgkmcnt(N)` behavior with non-zero N on RDNA 3 is
   ASSUMED to match the ISA manual.** Not yet measured on hardware. Slice 2
   is the measurement. (AMENDED: slice 2 verified the encoded ISA fields
   offline; device-side slack-wait behavior is still unmeasured.)

4. **The AMD-specific barrier IR op lowering in mechanism (A) is specified
   at the design level only.** No implementation. A follow-up spec will
   detail it if the owner rules (A) should be built.

5. **Configuration 2 landed as the one-plane cube-sync lowering rule, not
   the cubek `SyncPartialWait` strategy.** ~~Mechanism (B) is re-scoped to
   the single-plane `SyncPartialWait` strategy, due to cubek's
   plane-partitioned dataflow requiring cross-plane visibility for
   multi-plane configurations (§3.1). Configuration 1 (fence-slimming
   `sync_cube` with slack `lgkmcnt(N>0)` before `s_barrier`) is struck: on
   GFX6–11 a slack wait before `s_barrier` is illegal per LLVM's AMDGPU
   execution-synchronization model. Configuration 2 (single-plane barrier
   elimination) is the v1 adoption path, gated on `num_planes == 1` for both
   operands; the existing `Synchronous` strategy is the universal fallback
   for multi-plane.~~ (AMENDED 2026-11-30: Configuration 1 remains struck.
   Configuration 2 landed as the cubecl one-plane lowering rule
   (`SyncScope::Cube` lowers as the plane form when
   `CubeDim::num_elems() <= plane_dim`), not as a cubek `SyncPartialWait`
   strategy. cubek is unchanged. The SyncPartialWait strategy is the parked
   alternative — §3.1a. The rule is correct and inert on the spec grid;
   the paired timing is a null result. The `sync_lds_wait` primitive was
   built but is unused by the v1 mechanism.)

6. **The ISA-level delta between 0.11.4 and main's `sync_cube` is
   unverified.** §2's previous claims about 0.11.4-vs-main waitcnt/vscnt/
   gl0_inv changes conflated LLVM codegen with source. The actual source
   delta is the `amdgpu-synchronize-as local` metadata. The ISA
   delta must be measured by fence-counting in slice 1.

7. **Ring-depth support is explicitly deferred** to a follow-up PR. It is
   not part of M0.1.

8. **The configuration sweep (slice 4) classification is VERIFIED against
   the committed evidence at `spikes/009-cubecl-lds-wait/slice-4/`.** The split
   (28 selection / 0 mechanism / 1 parity) and medians (1.75×/1.31×/0.79×)
   are reproduced from the raw sweep data in `results/results.json` at the
   repository pin. The
   next-mechanism options (§12.2) are the author's synthesis from that
   evidence.

9. **Configuration 2's `SyncPartialWait` cubek strategy was not built.**
   Its design is preserved in the struck §3.1 "cubek adoption" for
   reference. The `sync_lds_wait` primitive it depends on was built and
   landed; the strategy itself was never implemented.

---

## 12. Configuration sweep and next-mechanism options

(AMENDED 2026-11-30: New section. The grid sweep evidence is at
`spikes/009-cubecl-lds-wait/slice-4/` (README and `results/results.json` at
the repository pin). Every
figure in this section is VERIFIED against the committed evidence at
that path.)

### 12.1 Configuration sweep (slice 4): cubek `matmul_auto` vs explicit vs rocBLAS

The sweep measured every cell of the 24-cell grid plus 5 reference cells
(29 cells) against rocBLAS (through `torch.matmul`). Three arms per cell:
cubek `matmul_auto` (the existing `Strategy::Auto`), the best launchable
explicit cubek configuration (best of the launchable explicit
configurations per cell — 10 of 12 requested; SimpleVecMat/DoubleVecMat
unavailable on this GPU), and rocBLAS. The cubecl baseline is upstream
main @ `d520efeaee` (VERIFIED against `results.json` `metadata.cubecl_sha`),
not the rule build; the one-plane rule was committed but is inert on every
grid cell (byte-identical ISA; see §5.4) so the baseline numbers are
unaffected. cubek is unchanged at `62e2c02f`. The rocBLAS window protocol
differs from §6.2: rocBLAS was measured in a separate container window after
each candidate run, not interleaved in the same window (declared deviation
in `results.json` `metadata.deviations`). The fp16 half-grid (cells G13–G24)
also deviates from §6.2's "bf16 throughout" constraint.

`Strategy::Auto` at cubek `62e2c02f` is a static rule — it dispatches to
`SimpleCyclicCmma` with a `SimpleUnit` fallback
(`crates/cubek-matmul/src/strategy.rs` `launch_auto`; VERIFIED against the
committed raw: `autotune_performed: false` in all 29 Auto arm records,
dispatch name "SimpleCyclicCmma (Auto two-step rule, first arm)"). There is
no runtime autotuning. The harness raced the explicit configurations itself per cell (12 requested,
10 launchable), selecting the best by median of 5 repeats.
The project's earlier "cubek baseline" numbers are therefore best-of-race figures.

**Classification rule** (VERIFIED against
`spikes/009-cubecl-lds-wait/slice-4/README.md` "Definitions" and
"Classification rule" at the repository pin). For
each of the 29 cells, the per-cell ratio of median times
(auto_median_t / rocBLAS_median_t) is computed from 5 repeats per arm,
and the per-cell classification uses three measures: `auto_median`
(Auto arm, 5 repeats), `best_median` (the best explicit configuration's
median across its 5 repeats), and `spread` = max−min of the Auto arm's
last 4 repeats (repeat 1 = warmup, excluded).
`selection_gap` = auto_median − best_median. Priority order:

- **parity**: `best_config ≤ rocBLAS` (best meets or beats rocBLAS).
- **selection**: `selection_gap > spread` AND `best_config > rocBLAS`
  (the auto-to-best gap is larger than the Auto arm's own repeat
  variability; a better selector could pick the winning configuration).
- **mechanism**: `selection_gap ≤ spread` (and not parity) — the gap
  between auto and best is within the Auto arm's own repeat noise; a
  selector change cannot reliably close it; a mechanism change is needed.

The G01 rocBLAS median (0.083665 ms) is declared corrupted in the sweep
data; 0.018876 ms (the minimum rocBLAS repeat on G01) is used in its
place. Without this substitution the classification is 27 selection / 0
mechanism / 2 parity and the median auto/rocBLAS ratio is 1.72× (both
figures recompute from the committed raw in `results/results.json` at the
repository pin; the corrected 1.75× and 28/0/1
split depend on it). Each median ratio is computed across the 29 cells
of the per-cell ratio of median times.

**Classification result** (primacy 5-repeat basis): 28 **selection** /
0 **mechanism** / 1 **parity** (S3 b4, where best/rocBLAS is 0.998× —
the only cell where any cubek configuration beats rocBLAS). Auto never
beats rocBLAS (per-cell auto/rocBLAS ratio range 1.25×–2.56×); `auto`
matches rocBLAS nowhere. Under the all-5-repeats sensitivity (spread
computed from all 5 repeats, no warmup exclusion) the split is 23
selection / 5 mechanism / 1 parity, with the mechanism cells being G01,
G05, G07, G13, G17. In these five cells the explicit configuration is
faster than `auto` on median (best/auto range 0.77×–0.84×; the
reclassification is driven by the wider spread when repeat 1 is included,
not by a median tie).

**Medians** (of per-cell ratios of median times; VERIFIED against the
`spikes/009-cubecl-lds-wait/slice-4/README.md` at the repository pin): auto/rocBLAS = 1.75× (cubek `auto` is 75%
slower than rocBLAS at the median), best/rocBLAS = 1.31×, best/auto =
0.79×. Ratio convention: these are time ratios (candidate median time /
rocBLAS median time, or best median time / auto median time); > 1 means
cubek SLOWER, < 1 means cubek faster. The median auto/rocBLAS is 1.75×
across 29 cells (per-cell range 1.25×–2.56×). The auto-to-best gap at
the median is 44 percentage points (1.75× → 1.31×; the best explicit
configuration closes 44 points of the gap `auto` leaves open).

**Key finding for next-mechanism selection:** the auto-to-explicit gap
(1.75× → 1.31×) confirms a **selector problem, not a mechanism problem**
on 28 of 29 cells. Even the best explicit configuration is, at the median,
31% behind rocBLAS (best/rocBLAS 1.31×). The best explicit is faster than
`auto` on all 29 cells (best/auto range 0.51×–0.97× in every cell); the
28/29 figure is the selection-classification split, not a speed comparison.
The auto selector picks a slower configuration on most cells. Fixing the
selector (or re-baselining the launch configuration per cell) may close
more of the gap than a new synchronization primitive.

### 12.2 Next-mechanism options

Based on the sweep classification (28 selection / 0 mechanism / 1 parity)
and the one-plane rule's null result, three options remain for closing the
cubek–rocBLAS gap:

#### Option 1: Re-baseline the cubek selector (lowest-risk next step)

The best explicit configuration is faster than `auto` on all 29 cells
(best/auto range 0.51×–0.97× in every cell; the 28/29 figure is the
selection-classification count — see §12.1). Re-baselining the launch
configuration per cell — selecting the explicit configuration that the
sweep identifies as the best per-cell launchable — would recover the
~44 percentage points the auto selector leaves on the table at the
median (1.75× → 1.31×, moving cubek from 1.75× to 1.31× relative to
rocBLAS).
**This is a configuration change, not a synchronization change.**
The one-plane rule stays landed; cubek's existing strategies are
unchanged. The cost is a per-cell configuration table or a heuristic
selector; the risk is that the "best" explicit configuration varies
with GPU load, driver version, and container userspace — the sweep's
window deviation note applies.

#### Option 2: LDS handshake / barrier emulation (mechanism A, §3.2)

Build the barrier emulation described in §3.2 and measure against the
best explicit configuration on the grid. The sweep shows no cell is
mechanism-limited (the best explicit never beats rocBLAS where `auto`
does not), so (A) would need to beat the best explicit to justify its
complexity. **Low expected return** given the selection-dominant
classification.

#### Option 3: GFX12 split barrier (`BackOffBarrier`)

On GFX12 (RDNA 4), the split barrier allows slack waits ahead of
`s_barrier` — the GFX6–11 rule that requires a full drain is lifted.
A multi-plane `SyncPartialWait`-style strategy with slack waits at
stage boundaries and `s_barrier` at ring-wrap becomes legal. This is
a **hardware-gated** option: it requires GFX12 hardware
(not gfx1151), and the slack-wait primitive (`sync_lds_wait`) is
already built. No measurement exists.

---

## 13. M0.1 close-out — evaluated 2026-12-01

### 13.1 Mechanism verdicts

**Configuration 1** (tighten `sync_cube` with slack waits):
**Struck.** On GFX6–11 (gfx1151 is GFX11.5), LLVM's AMDGPU
execution-synchronisation model states that "there cannot be any outstanding
memory operations before issuing the `s_barrier` instruction"
(https://www.llvm.org/docs/AMDGPUExecutionSynchronization.html, read
2026-11-29). A slack `lgkmcnt(N>0)` before `s_barrier` is illegal on this
hardware; the full drain is mandatory. The only way to avoid it is to not
have the barrier — configuration 2. The GFX6–11 barrier rule (§3.1) invalidates
this configuration; it was never built.

**Configuration 2** (one-plane cube-sync lowering rule):
**Built, sound, inert on the project's grid.** The rule lowers
`SyncScope::Cube` to the plane form when the compiled cube's total thread
count fits in one wavefront (`CubeDim::num_elems() <= plane_dim`). Every
grid cell and every encoder cell compiles to `cube_dim=(32,8,1)` — eight
planes — so the rule never fires on the spec grid. The paired timing on the
five one-plane boundary controls where it fires is a null result (ratio
spread 0.90–1.02; does not resolve a speedup or a regression).
(VERIFIED at `spikes/011-one-plane-cube-sync/isa/README.md` and
`spikes/009-cubecl-lds-wait/slice-3/README.md` §8.)

The rule source is committed at cubecl fork branch
`feat/one-plane-cube-sync` @ `7ebf97113`
(`cubecl-llvm/src/shared/polyfill/synchronization.rs`). cubek is unchanged
at `62e2c02f`.

**Spike 012** (LDS producer/consumer handshake in place of the stage-boundary
cube barrier):
**INVALIDATED.** The handshake is correct on all 29 cells (0 flagged, 0
non-finite) and stress-clean (9 cells × 1000 iterations, 0 mismatches,
0 hangs), but it gives no gain: median 0.76× against the per-cell best
static variant, regressing on 28 of 29 cells. cubek's cooperative loading
makes every compute plane depend on all loading planes, so a per-plane
handshake degenerates into the rendezvous it replaces. The same-algorithm
control (handshake vs `DoubleCyclicCmma` with `s_barrier`) has median ratio
1.078 — the sync-mechanism delta does not resolve above run-to-run noise.
(VERIFIED at `spikes/012-lds-handshake/README.md`, read 2026-12-01.)

### 13.2 Selection, not mechanism: the grid sweep

The configuration sweep across the 29-cell grid (24 spec + 5 reference) at
cubek `62e2c02f` classified every cell as **selection** or **parity** —
zero mechanism cells on the primacy basis:

| Metric | Value |
|---|---|
| Auto / rocBLAS median (static `Strategy::Auto`) | 1.75× |
| Best explicit / rocBLAS median | 1.31× |
| Best explicit / Auto median | 0.79× |
| Classification (5-repeat primacy) | 28 selection / 0 mechanism / 1 parity |

`Strategy::Auto` at cubek `62e2c02f` is a static rule, not an autotune
(VERIFIED: `autotune_performed: false` in all 29 records). The best
launchable explicit configuration is faster than `Auto` on all 29 cells
(best/auto range 0.51×–0.97×). Fixing the selector — not a new
synchronisation primitive — would recover ~44 percentage points at the
median. The clean classification (28 selection / 0 mechanism) means
**no CubeCL-level synchronisation work pays on this grid**: the gap
between `Auto` and the best launchable variant is a selector deficit,
not a mechanism deficit.
(VERIFIED at `spikes/009-cubecl-lds-wait/slice-4/README.md` and
`results/results.json` at the repository pin.)

### 13.3 Production path and the pinned-stack gap

**Production** calls Burn's `MatmulStrategy::Autotune` at burn-cubecl
`0.22.1`, not cubek's static `Strategy::Auto`. The autotune races explicit
tile-DSL routines; the tiled cmma routine is gated out for plain operands at
`0.22.1` and was admitted to the race in a test run, where it moved the
median time under 1% (B/A = 1.007) and was picked nowhere.
(VERIFIED at `spikes/009-cubecl-lds-wait/production-path.md` and
`spikes/009-cubecl-lds-wait/burn-admission/README.md`.)

**Production at the pinned stack** (burn-cubecl `0.22.1`, cubek `0.3.1`):
Burn's race is 1.22× rocBLAS median on the 29 cells.
(VERIFIED at `spikes/009-cubecl-lds-wait/burn-admission/README.md` §1.)

### 13.4 Burn main closes the gap: the pin bump

Burn `main` (`b4c723732`, 0.23.0-pre.3), with cubecl at `1f933c3285`
(0.12.0-pre.2) and cubek at `736edc9606` (0.4.0-pre.2), races its tile-DSL
matmul at **0.93× rocBLAS median** (0.955 by minima; host-timed, read as
parity with rocBLAS on this GPU). Burn main is 26% faster than the best
explicit variant at the median (`best(V)/M = 1.260`) and faster
on 24 of 29 cells. The multi-level variants are not candidates in the race
— Burn `main` races tile-DSL routines only.
(VERIFIED at `spikes/009-cubecl-lds-wait/burn-main-race/README.md`.)

**The pin bump** (spike 013) re-pins the project's stack to those exact
three revs:

| Crate set | Revision | Version |
|---|---|---|
| `burn`, `burn-cubecl`, `burn-signal` | `b4c723732f2819c5952df1a54b9f587b6a3e477a` | 0.23.0-pre.3 |
| `cubecl` (+ subcrates) | `1f933c32852973c052e2eac3ae08eb62235aa725` | 0.12.0-pre.2 |
| `cubek` | `736edc96064e5a5e8ac3cd19d47dd41dfef842dd` | 0.4.0-pre.2 |

The lock resolves exactly one cubecl and one cubek — no version split.
(VERIFIED: burn's workspace `Cargo.toml` pins `cubecl` at `1f933c3285` and
`cubek` at `736edc9606`; cubek's `Cargo.toml` pins `cubecl` at `1f933c3285`;
the harness `Cargo.lock` resolves one version of each.)

**Parity** at the new pins: 21/21 cases pass their tolerances with zero
non-finite outputs. The 12 GEMM cases (S1/S2/S3 at b1/b4/b8/b16) all have
RFE 1.66e-3 vs baseline 1.66e-3, tolerance 3.32e-3. The attn and STFT error
agree with the spike 002/008 figures at the older pins; the bump does not
move the numerics.
(VERIFIED at `spikes/013-pin-bump/README.md` §1.)

**Perf gate** (minimum over shapes of the burn/rocBLAS median ratio,
threshold 0.75 per `spec/perf-gate.md` §0):

| Batch | Min median ratio | Shape | Gate |
|---|---|---|---|
| 4 | 0.903 | S2 | OPEN |
| 16 | 0.903 | S1 | OPEN |

The gate opens on the bumped stack, where the previous pins closed it (min
ratio 0.784 at batch 4, 0.704 at batch 16). On the stricter ratio of minima
the batch-4 minimum is 0.756, still above 0.75. Every gate cell is decided
for the tile-DSL staged matmul (`cube-staged-matmul units=4x4x1 planes=2x4`;
S2_b16, S3_b4 and S3_b16 add `cubes=m-strips-4`).
(VERIFIED at `spikes/013-pin-bump/README.md` §2–3, Verdict: VALIDATED.)

### 13.5 M0.1 acceptance

The perf gate's acceptance criterion (quoted from `spec/perf-gate.md` §0):
"CubeCL HIP bf16 GEMM at or above 75 percent of rocBLAS TFLOPS on the
Whisper-large-v3-turbo encoder GEMM shapes, at batch 4 and batch 16 windows,
taking the minimum over shapes of the median ratios."

**MET** by the pin bump. The minimum burn/rocBLAS median ratio is 0.903
at both batch windows, above the 0.75 threshold. No mechanism built in
this project contributed: the landed one-plane lowering rule is inert on
the grid, and no other mechanism was built. The gap was closed by upstream's
tile-DSL work on burn `main`, reached through a pin bump.

### 13.6 Layer ruling: "GEMM work happens at the CubeCL level" — as tested

The original premise — that the rocBLAS gap on gfx1151 is a synchronisation
or selection problem in cubecl/cubek that a mechanism in this project could
close — was tested and the answer is **no**.

The grid sweep classified zero cells as mechanism-limited: on every cell,
a better selector could pick a faster launchable configuration. The one
mechanism that was built (the one-plane lowering rule) is inert on every
grid shape. The LDS handshake, which replaced `s_barrier` with a flag
protocol at the stage boundary, regresses on 28 of 29 cells.

Burn `main` reaches parity with rocBLAS (0.93× median, 0.955 by minima)
through upstream tile-DSL kernel work — a matmul path that does not go
through cubek's multi-level pipeline at all. The tile-DSL routines on
`main` are faster than every launchable cubek variant on
24 of 29 cells (median `best(V)/M = 1.260`).

**Ruling:** no GEMM work at the CubeCL synchronisation or selection level
pays on this evidence. The remaining difference to rocBLAS at the pinned
stack (0.93× vs 1.0×) is kernel micro-architecture — upstream's tile-DSL
work. The project reaches parity through a pin bump, not a mechanism.

### 13.7 What carries forward

Two cubecl fork branches were built and reviewed during M0.1. They are
contributions to the upstream project, not levers of the Colcheia project;
nothing in Colcheia depends on them landing.

- `feat/amd-lds-count-wait` @ `feb32ba27`: the `sync_lds_wait` primitive
  (7 commits, 11 paths in cubecl only). Emits `s_waitcnt` with comptime
  slack counts on AMDGPU.
- `feat/one-plane-cube-sync` @ `7ebf97113`: the one-plane cube-sync
  lowering rule (2 commits in `cubecl-llvm` only). Lowers `SyncScope::Cube`
  as the plane form on one-plane cubes.

Both are correctness-verified and carry paired timing or ISA evidence.

### 13.8 What is deliberately not carried

- **The `SyncPartialWait` cubek strategy** (§3.1a): designed but not built.
  It gates on `num_planes == 1`, and no grid cell is one-plane. The
  strategy would be inert on the project's shapes for the same reason the
  lowering rule is; the per-plane handshake (spike 012) showed that even a
  correct rendezvous replacement regresses on the multi-plane grid. Parked.
- **The barrier-emulation mechanism** (mechanism A, §3.2): designed but not
  built. It would emulate `OpaqueType::Barrier` and `copy_async` on AMD
  through LDS atomics and spin-waits. The grid sweep shows no mechanism
  payoff on any cell, and the tile-DSL path on burn `main` already beats
  every cubek variant without a barrier. The complexity (concurrent LDS
  data structure with phase-bit protocol) is not justified by the evidence.

### 13.9 M0.2: dispositioned, not closed

The hand-written conv kernel (spike 007) is INVALIDATED at the 2× line on
the deep conv and is nonetheless the stem path; no vendor-library route
exists. Its promotion into `crates/colcheia-kernel/` is wired behind the
conv re-time at the bumped pins (spike 014). M0.2 is dispositioned and in
flight — it is not closed by M0.1.

### 13.10 Next milestone: M1 — the Whisper encoder

M1 builds the first engine code: a Whisper-large-v3-turbo encoder in Burn
that matches the PyTorch reference, with a full encoder-line RTF
measurement against the CTranslate2 baseline on this box. It covers the
encoder module (stock Burn conv1d stem + 32 pre-LN blocks + final LN,
plus the log-mel frontend on burn-signal's native STFT), the weight loader
from the safetensors checkpoint, the conformance harness against PyTorch
fp32 reference, and the RTF measurement with bottleneck breakdown. F16
throughout. Its design is in `spec/m1-whisper-encoder.md`. The
roadmap's M1 table rows (bf16, wrapping `rfft_400`) predate the spec
and are superseded by it — the spec's dtype is F16 and the STFT path is
burn-signal's native Bluestein with a spike-backed fallback condition.

### 13.11 Contention audit

Three evidence sets were audited for co-tenant interference:

- **Grid sweep** (slice-4): 406 configuration records — 29 cells × 14
  configurations (348 observed, 58 recorded-unavailable) — with one
  co-tenant snapshot per record. `gpu_busy_percent` was 0–8% at every
  reading.

- **Burn-main-race**: 29 cell records. Each carries M + C + up to 22
  variant-timing records (638 total across the set) plus one
  `co_tenants_before` and one `co_tenants_after` snapshot per cell (58
  readings total). These 58 `gpu_busy_percent` readings span 0–100%:
  19 readings exceed 8% (G06 92/100, G07 100/100, G10 100/100, G08
  100/2, G11 100/2, G17 0/100, G18 100/43, G19 77/2, G16 75/3, G14 35/3, G15
  13/83, G13 0/66, G05 1/43, G09 1/97). During part of the race a
  co-tenant (comfyui) held ~7.3 GiB GPU memory. The set-level medians
  agree on direction (0.93 median-based, 0.955 min-based, both under 1.0);
  26 of 29 cells keep direction. Three cells flip under the min (G02
  0.980→1.001, G10 1.102→0.823, G11 1.165→0.978), two of them in the
  >8% set, none changing the set conclusion.

- **Pin bump** (spike 013): 21 cell records plus one
  `cotenant_before.txt` / `cotenant_after.txt` pair
  (`gpu_busy_percent` 0/0).

Per-cell noise floors: the burn-admission README states "the run-to-run
spread of the race on this GPU is on the order of a few percent." The
admission re-check set (`spikes/009-cubecl-lds-wait/burn-admission/results/recheck/`,
4 cells: G01, G04, G13, S2_b4) spans −15.0% to +11.0% between committed
and re-measured burn-arm values (G01 stock min −15.0%, G13 stock median
+11.0%). The four cells' burn arms all fall within ±15%. G13's rocBLAS
baseline moves −72.2% (1.1237→0.3120 ms), but this is on the C arm and
does not reach any burn-side number. Spike 012's same-algorithm control
(handshake vs `DoubleCyclicCmma` with identical tiling) has median ratio
1.078 (VERIFIED at `spikes/012-lds-handshake/README.md`).

The rocBLAS window protocol differs between evidence sets: the grid sweep
measured rocBLAS in a separate container window after each candidate run;
the pin-bump gate cells were measured with both sides sharing one kernel
driver and one GPU, with named userspace versions (torch
2.10.0+rocm7.13.0a20260513 vs candidate `cubecl_hip_sys_version`
7.14.6085002).

---

## Sources cited (additions for close-out)

- Spike 013 (pin bump): `spikes/013-pin-bump/README.md` (this repository,
  the pin-bump branch; Verdict: VALIDATED, gate opens at
  0.903/0.903)
- Spike 012 (LDS handshake): `spikes/012-lds-handshake/README.md` on `main`,
  Verdict: INVALIDATED (correctness-verified, 24% median regression)
- Spike 009/slice-4 (grid sweep): `spikes/009-cubecl-lds-wait/slice-4/`
  on `main` at the repository pin named in `README.md`
- Spike 009/burn-admission: `spikes/009-cubecl-lds-wait/burn-admission/`
  on `main`
- Spike 009/burn-main-race: `spikes/009-cubecl-lds-wait/burn-main-race/`
  on `main`
- Spike 009/production-path: `spikes/009-cubecl-lds-wait/production-path.md`
  on `main`