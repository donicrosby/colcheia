# serving-deployment Specification

## Purpose

Define a secure, configurable Compose deployment for the published serving
image, including operator setup, health reporting, and persistent model files.

## Requirements

### Requirement: Compose configuration supplies the serving service

The deployment SHALL provide a serving service using the tagged published image,
an environment file, host-local port publication, device access, a named cache
volume, a health check, bounded logs, and a stop grace period.

#### Scenario: Rendering with an empty token
- **WHEN** an operator copies the example configuration to `.env`, leaves `COLCHEIA_API_TOKEN` empty, and runs `docker compose config` with the required image tag and host group IDs set
- **THEN** Compose renders the configuration without requiring a non-empty token; the server, not Compose interpolation, enforces authentication at startup
- **AND** the service uses `env_file`, not an `environment` map that sets omitted optional variables to empty values
- **AND** the server binds `0.0.0.0:8000` inside the container and publishes port 8000 on host loopback only
- **AND** the ROCm device mappings and numeric host video and render group IDs are supplied, with the default seccomp profile retained
- **AND** one named cache volume, a `/health` probe, `restart: unless-stopped`, bounded log rotation, and an eleven-minute stop grace period are configured
- **Proved by:** `docker compose config` and inspection of `compose.yaml` and `.env.example`.

### Requirement: Operators prepare a private environment file

The deployment SHALL document an environment file containing the settings
needed to run the service and shall require the operator to protect its token.

#### Scenario: Copying the example settings

- **WHEN** an operator prepares a deployment from `.env.example`
- **THEN** the documented steps copy it to `.env` and run `chmod 600 .env`
- **AND** the root `.gitignore` excludes `.env` without excluding `.env.example`
- **AND** the file names the image tag, numeric host device group IDs, hub cache, model, container bind, and an uncommented empty `COLCHEIA_API_TOKEN`; unused optional settings remain commented out
- **Proved by:** inspection of `.env.example` and the README's Running with Compose section, and `git check-ignore --no-index` on both environment file paths.

#### Scenario: Generating the required token

- **WHEN** an operator follows the startup instructions
- **THEN** the instructions require generating a strong token and inserting it in `.env` before `docker compose up`
- **AND** the token is not supplied as a shared example value
- **Proved by:** inspection of `.env.example` and the README's Running with Compose section.

### Requirement: Unauthenticated non-loopback startup is refused

The deployment SHALL leave authentication enforcement to the server and
explain that its container bind requires a token.

#### Scenario: Starting without a token

- **WHEN** the container starts with the specified non-loopback bind and `COLCHEIA_API_TOKEN` unset or empty
- **THEN** the server exits before serving and reports an error naming `COLCHEIA_API_TOKEN`; the configured restart policy can restart the failed container
- **AND** `Config::ensure_authenticated_if_exposed` enforces the refusal after the token is read
- **Proved by:** the server's `Config::ensure_authenticated_if_exposed` and startup path, plus the deployment's `.env.example` and `compose.yaml`.

### Requirement: The service exposes its health status

The deployment SHALL provide a health check against the server's `/health`
endpoint and document how an operator observes its status.

#### Scenario: Starting the service

- **WHEN** an operator starts the service with a valid token, working image and host prerequisites, and the server responds successfully to `/health`
- **THEN** the container reaches a healthy status observable with `docker compose ps`
- **AND** the health check's startup period allows time for model loading; health is not itself an inference test
- **Proved by:** `docker compose up -d`, `docker compose ps`, and the health-check configuration in `compose.yaml` on a compatible host.

### Requirement: The model cache persists until deliberately removed

The deployment SHALL persist the model hub cache in a named volume and
document how to remove it and the consequence of doing so.

#### Scenario: Removing the cache

- **WHEN** an operator intentionally resets the deployment with `docker compose down --volumes`
- **THEN** the named cache volume is removed and cached hub files must be fetched again when needed
- **AND** the README distinguishes this from an ordinary restart and explains when to use the command
- **Proved by:** inspection of `compose.yaml` and the README's Running with Compose section; verify volume removal and cold fetch on a compatible host.

### Requirement: Local models name their engine

The deployment SHALL document that a model directory must be accessible in the
container and requires the corresponding engine setting.

#### Scenario: Selecting a local model directory

- **WHEN** `MODEL` refers to an accessible local model directory
- **THEN** the operator sets `ENGINE` to the engine that reads that directory
- **Proved by:** `Config::model_inputs`, `.env.example`, and the README's Running with Compose section.

### Requirement: A latched engine exits under the restart policy

After an engine-call error latches the server, the process SHALL refuse new
transcription, let in-flight requests finish or reach their existing deadlines,
and exit with a failure code so the Compose `restart: unless-stopped` policy starts a
fresh container. The restarted server SHALL load a new engine and make
`/ready` answer 200 without operator intervention.

#### Scenario: A latched server restarts through the restart policy

- **WHEN** an engine call returns an error after startup, latching the server
- **THEN** new transcription requests are refused with the existing shutdown
  response
- **AND** in-flight requests finish or reach their existing inference and write
  deadlines
- **AND** the process exits with a non-zero code
- **AND** the Compose restart policy starts a fresh container whose `/ready`
  answers 200 once engine loading completes
- **Proved by:** nothing pins it yet; the deployment task's evidence will.

#### Scenario: Drain exceeds the permitted grace

- **WHEN** a terminated container does not exit within its stop grace
- **THEN** Docker may forcibly stop it and start a fresh instance, rather than
  waiting for uncancellable device work
- **AND** the stop grace exceeds the configured inference deadline for the
  supplied deployment settings
- **Proved by:** nothing pins it yet; the deployment task's evidence will.
