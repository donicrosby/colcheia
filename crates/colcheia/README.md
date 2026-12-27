# colcheia

The facade crate: the one crate that names both sides of the engine — the
executor and the model crates.

## What it does

A serving binary needs to know which architectures exist and how to start
them. The answer here is explicit: `ARCHITECTURES` is a compile-time list
with one entry per model crate, mapping the architecture's name constant to
the factory that registers and starts its engine. There is no
auto-registration and no dynamic loading. A lookup fails closed: an unknown
name is refused with the refused name and the registered set.

The crate also re-exports the model glue the serving surface composes — the
architecture types, the long-form entry points and the executor's startup
types — so the serving crate names the facade and never a model crate.

## What lives here

- The compile-time architecture list (`ARCHITECTURES`), its lookup
  (`architecture`) and the startup entry point (`start_engine`).
- `ServeArguments`: the settled serving arguments an architecture's factory
  builds from — the device and the detector's weights path.
- `architecture::whisper`: the per-model registration module, the only place
  the facade's generic list meets a concrete model.

Belongs elsewhere: the registry, the startup sequence and the checkpoint
resolution live in `colcheia-executor`; a model's own code lives in its
model crate; the HTTP surface lives in `colcheia-audio-server`. Adding a
model means adding its crate and one entry here — the list is the seam.

## Using it

Build `ServeArguments` from the settled device and the detector weights
path, pick a `CheckpointSource`, then call `start_engine` before any
listener binds. The returned `EngineStartup` and `ArchitectureId` are what
the serving layer serves.

`start_engine` panics when the list is empty: a build that ships an empty
list cannot serve anything, and that is a build defect, not a runtime
condition. Architecture names are looked up through `architecture`, never
matched on the side — the refusal names the unknown name and the
registered set.

## What it does not do

No discovery and no loading at run time: an architecture absent from the
list does not exist for the server. One entry is started per process — the
list's first; per-request transcription composition lives in the
executor's pipeline.
