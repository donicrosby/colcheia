# audio-serving Delta

## ADDED Requirements

### Requirement: The serving binary takes its model input through the executor's resolution

The serving binary SHALL take its model input — `--model`/`MODEL` (a remote
reference or a local directory), `--engine`/`ENGINE` and the optional pin
`--revision`/`REVISION` — and SHALL map them to the executor's typed
checkpoint source before any device opens: the pin carried as given, its
contract enforced by the executor's resolve. The model home is the
executor's to resolve; the served engine is whatever the registry resolved.

#### Scenario: A local directory serves with its engine type
- **WHEN** the model input is an existing local directory and the engine input names the engine that reads it
- **THEN** the configuration maps to `Local { path }` with no revision, and the registry's entry for the engine name serves
- Proved by: host test `a_local_directory_maps_to_the_local_source_with_its_engine` in `crates/colcheia-audio-server/tests/startup.rs`

#### Scenario: A remote reference with a tag pin resolves the pinned tag
- **WHEN** the model input is a remote reference and the revision input is a tag name
- **THEN** the configuration maps to `Remote { reference, revision: Pinned(tag) }` with the tag carried exactly as given
- Proved by: host test `a_remote_reference_with_a_tag_pin_maps_the_pin_as_given` in `crates/colcheia-audio-server/tests/startup.rs`

#### Scenario: A remote reference with a full sha pin resolves the pinned sha
- **WHEN** the model input is a remote reference and the revision input is a full commit sha (forty hex)
- **THEN** the configuration maps to `Remote { reference, revision: Pinned(sha) }` with the sha carried exactly as given, and the executor's resolve passes the pin
- Proved by: host test `a_remote_reference_with_a_full_sha_pin_passes_the_configuration_and_resolves` in `crates/colcheia-audio-server/tests/startup.rs`

#### Scenario: A remote reference without a pin resolves latest
- **WHEN** the model input is a remote reference and no revision input is given
- **THEN** the configuration maps to `Remote { reference, revision: Latest }`
- Proved by: host test `a_remote_reference_without_a_pin_resolves_latest` in `crates/colcheia-audio-server/tests/startup.rs`

#### Scenario: A missing model input refuses startup before any device opens
- **WHEN** neither the flag nor the variable carries a model input
- **THEN** startup exits non-zero with the parser's text naming the model input, before any device is opened and before any request
- Proved by: host test `a_missing_model_is_refused_before_any_device_is_opened` in `crates/colcheia-audio-server/tests/startup.rs` — the device opener's call counter stays at zero

#### Scenario: An unparseable model reference refuses startup
- **WHEN** the model input is neither an existing local directory nor a plain `org/name` reference
- **THEN** the startup refusal names the model input only, before any device opens
- Proved by: host test `an_unparseable_model_reference_is_refused_naming_the_model_input` in `crates/colcheia-audio-server/tests/startup.rs`

#### Scenario: A local directory without an engine is refused naming the engine
- **WHEN** the model input is an existing local directory and no engine input is given
- **THEN** the startup refusal names the engine input, before any device opens
- Proved by: host test `a_local_directory_without_an_engine_is_refused_naming_the_engine` in `crates/colcheia-audio-server/tests/startup.rs`

#### Scenario: A pin that is neither a sha nor a tag is refused
- **WHEN** the revision input is neither a full commit sha nor a tag name — a pin that is all hex reads as a commit sha, and only the full forty is one
- **THEN** the executor's resolve refuses the pin with the typed refusal naming the revision input, before any device opens
- Proved by: host test `a_pin_that_is_neither_a_sha_nor_a_tag_is_refused_naming_the_revision` in `crates/colcheia-audio-server/tests/startup.rs`

#### Scenario: An unknown engine name is refused naming the registered set
- **WHEN** the engine input names no architecture the registry carries
- **THEN** the startup refusal names the unknown name and the registered set
- Proved by: host test `an_unknown_engine_name_is_refused_naming_the_registered_set` in `crates/colcheia-audio-server/tests/startup.rs` and host test `the_facade_registry_refuses_an_unknown_engine_naming_the_registered_set` in `crates/colcheia-audio-server/tests/startup.rs`

#### Scenario: The served architecture is the registry's resolution of the input
- **WHEN** two architectures are registered and the configuration carries a remote reference, with or without an engine input
- **THEN** the engine input names the entry that serves; with no engine input the registry's own resolution serves — and no engine name appears in the binary
- Proved by: host tests `the_registry_resolves_the_engine_the_input_names` and `a_remote_reference_without_an_engine_resolves_the_registry_default` in `crates/colcheia-audio-server/tests/startup.rs` — the registry is faked at the seam and records the engine input it resolved

### Requirement: The server's configuration flags mirror its environment variables

The serving binary SHALL take its configuration from long flags parsed
with clap's derive API, one per environment-read input,
`--<kebab-case of the input>`; precedence runs flag, environment
variable, default. The authentication token stays environment-only,
never a flag: a flag's value is visible in the process list. An unknown
flag or invalid value exits non-zero with the parser's text before any
device is opened; exposure-and-authentication applies to the resolved
value whatever its source.

#### Scenario: A flag overrides a set environment variable
- **WHEN** an input's environment variable is set and its flag is given with a different value
- **THEN** the resolved configuration carries the flag's value
- Proved by: host test `a_flag_overrides_a_set_environment_variable` in `crates/colcheia-audio-server/tests/startup.rs`

#### Scenario: The environment alone configures as before
- **WHEN** no flag is given and the environment variables carry the configuration
- **THEN** every input resolves exactly as before the flags existed: the variable's value, or the default where the variable is unset
- Proved by: host test `the_environment_alone_configures_as_before` in `crates/colcheia-audio-server/tests/startup.rs`

#### Scenario: An unknown flag exits non-zero before any device is opened
- **WHEN** the binary is invoked with a flag it does not define
- **THEN** the process exits non-zero with the parser's text before any device is opened, and that text names the failing argument only: no other argument's value — a model input given by flag — is echoed, and the text for a refused or unknown flag never carries that flag's value
- Proved by: host test `an_unknown_flag_exits_before_any_device_is_opened` in `crates/colcheia-audio-server/tests/startup.rs` — the failure text names the failing flag and contains none of the other flags' value strings, nor the value attempted with `--token`

#### Scenario: A repeated flag is refused
- **WHEN** the binary is invoked with the same flag twice
- **THEN** the process exits non-zero with the parser's text before any device is opened, naming the repeated flag
- Proved by: host test `a_repeated_flag_is_refused` in `crates/colcheia-audio-server/tests/startup.rs`

#### Scenario: Exposure without authentication is refused from a flag value
- **WHEN** the bind address arrives by flag, is non-loopback, and no token is configured
- **THEN** startup is refused exactly as when the same address arrives by environment: exposure-and-authentication applies to the resolved value whatever its source
- Proved by: host test `exposure_without_authentication_is_refused_from_a_flag_value` in `crates/colcheia-audio-server/tests/startup.rs`

#### Scenario: The token is refused as a flag
- **WHEN** the binary is invoked with `--token`
- **THEN** `--token` is an unknown flag: the process exits non-zero with the parser's text before any device is opened, and the token arrives only through its environment variable
- Proved by: host test `the_token_is_refused_as_a_flag` in `crates/colcheia-audio-server/tests/startup.rs`
