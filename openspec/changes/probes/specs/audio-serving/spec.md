# audio-serving Delta

## MODIFIED Requirements

### Requirement: The server binds loopback by default and authenticates broader binds

The server SHALL bind `127.0.0.1:8000` by default, SHALL refuse startup on a
non-loopback bind without a configured token, and SHALL require the matching
bearer token on every request outside the two probe paths when one is
configured.

#### Scenario: The default bind is loopback
- **WHEN** no bind configuration is set
- **THEN** the server listens on `127.0.0.1:8000`
- Proved by: host test `config_defaults_are_loopback` in `crates/colcheia-audio-server`

#### Scenario: Exposure without authentication refuses startup
- **WHEN** the bind address is non-loopback and no token is configured
- **THEN** startup fails with a log line naming the refusal, and the process serves nothing
- Proved by: host test `non_loopback_without_token_refuses_startup` in `crates/colcheia-audio-server`

#### Scenario: A configured token is required and compared in constant time
- **WHEN** a token is configured and a request to a served path carries no token, a wrong token, or the matching token
- **THEN** the first two are answered 401 and the third is served; the presented token is digested with SHA-256 and the digest compared to the configured token's digest in constant time, and the token appears in no log line or error body
- Proved by: host tests `token_required_when_configured`, `wrong_token_is_401`, and `wrong_length_token_is_401` in `crates/colcheia-audio-server/tests/auth.rs`
