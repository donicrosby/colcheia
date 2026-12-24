# colcheia-whisper-harness

The engine's measurement harness: the conformance binary (`whisper-conform`)
and the timing binary (`whisper-rtf`), with the committed golden tree.
`whisper-conform` runs the conformance sub-tests — the golden encoder and
frontend comparisons, the property checks, the loader check, and the decoder
sub-tests — and writes one result document per sub-test under
`results/raw/<subcommand>/`, exiting nonzero on a mismatch or error.
`whisper-rtf` runs the encoder timing line and the decode and long-form serve
protocols, writing a timing record per run under `results/raw/rtf/`.

## Building and testing

```sh
cargo build -p colcheia-whisper-harness
cargo test -p colcheia-whisper-harness
```

The device runs, their required environment, and the container invocation are
documented in the engine crate README's "Running on the GPU" section
(`crates/colcheia-whisper`).

## Dependencies

- `clap` — the two binaries' command-line parsing: derive-declared subcommand
  enums and flag structs, including the model-input environment overrides
  (`MODEL`, `ENGINE`, `REVISION`), which the parser reads itself. Pinned at `=4.6.10` (crates.io);
  license MIT OR Apache-2.0, read from the pinned version's published
  metadata.
