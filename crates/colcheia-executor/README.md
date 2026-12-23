# colcheia-executor

Shared, model-independent engine startup and execution primitives: the
architecture registry, the startup device factory, and checkpoint
resolution from the shared model home. No model type appears in this
crate's interface; the model crates consume the traits.

## Dependencies

- `hf-hub` at `1.0.0` (crates.io; `default-features = false`, features
  `blocking` and `rustls-tls`): the Hugging Face Hub client. The
  checkpoint resolution's hub-backed loader drives it — it resolves a
  remote reference's revision to the commit the hub names and downloads
  only the checkpoint files an architecture declares, through the client's
  own cache, so a model home the hub's tooling laid is served without a
  request. When no token is configured explicitly, the client attaches the
  hub's implicit credential to every fetch — the `HF_TOKEN` variable, then
  the `HF_TOKEN_PATH` file, then the `token` file under the hub home, read
  at the tag — and the serving configuration will carry the explicit token
  when it gains the knob. The features: `blocking` for the synchronous client the startup
  path calls, `rustls-tls` as the TLS backend (the client's default TLS
  stays off). The pin is declared in the workspace dependency table.

## Development dependencies

- `tiny_http` at `0.12.0`: the loopback hub the loader tests start; no test
  touches the network beyond the server the test itself starts.

## Testing

`cargo test -p colcheia-executor` runs the unit tests, including the
checkpoint-resolution suite against the loopback hub.
