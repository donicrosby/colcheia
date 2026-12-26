# colcheia-executor

The serving and testing spine: it resolves the model input to a
checkpoint directory, settles the startup device, registers and starts
architectures, and holds the decode and pipeline composition every
served engine shares.

## What it does

Serving starts from a model input — a remote reference or a local
directory — and a run needs a checkpoint directory and a started engine.
The checkpoint resolution settles the first: a remote reference is
resolved through the shared model home by a registered loader, fetching
only the files the architecture names; a local directory is read as it
stands. A revision pin is taken exactly as given. Loaders register by
open name; the hub-backed loader is the first registration and serves by
default.

The registry and the startup sequence hold the type-erased registry and
the engine startup: architectures register by identifier, load from a
`CheckpointSource`, and resolve typed again. The device factory builds
the startup device once, before the listener binds, and never falls back
to the portable CPU runtime — CPU inference is not the served line.

The decode and pipeline modules hold what every served engine shares:
the decode building blocks (beam decode over a `BeamSearch`, timestamped
segments, the decode-with-slot trait) and the long-form pipeline that
composes windowing, the detector and the model's per-window decode. The
tensors run on burn; the composition knows no model.

## What lives here

- `checkpoints` and `checkpoint`: the model home, the `CheckpointLoader`
  trait, the `LoaderRegistry`, the hub-backed loader, `CheckpointSource`
  and `Revision`.
- `architecture`, `registry` and `startup`: the `Architecture` trait,
  the `ArchitectureRegistry` and `EngineStartup`.
- `device`: the startup device factory.
- `decode` and `pipeline`: the shared decode building blocks and the
  long-form composition.

Belongs elsewhere: a model's own forward passes belong to the model
crate; the compile-time list of architectures belongs to the facade
crate; the HTTP surface belongs to `colcheia-audio-server`. An algorithm
not specific to one model lives here or in its own crate, never inside
a model's crate.

## Using it

Callers meet the crate in one order: resolve the model input, settle the
device with `first_present_device`, build an `EngineStartup`, register
an `Architecture`, start it from the `CheckpointSource`. The facade crate
composes exactly this order; a new caller composes the same.

The device factory probes the compiled-in accelerator runtimes most
capable first and answers a typed absence when none is present; the
probe never panics and never silently falls back. The registry resolves
an engine typed: a wrong type or a missing load is a typed error, never
a panic.

Tests resolve their checkpoints through `test_support` — the same
resolution, with its inputs read from the environment.

## What it does not do

It serves no socket: the HTTP surface is the serving crate's. It picks
no model: the architecture list is the facade's. The served line has
been measured on the HIP runtime; other runtimes are not measured,
never excluded.
