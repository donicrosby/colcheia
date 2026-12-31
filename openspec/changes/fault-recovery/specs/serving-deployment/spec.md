# serving-deployment Delta

## MODIFIED Requirements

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

## ADDED Requirements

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
- **Proved by:** the deployment-task integration evidence (`docker inspect` state transitions).

#### Scenario: Drain exceeds the permitted grace

- **WHEN** a terminated container does not exit within its stop grace
- **THEN** Docker may forcibly stop it and start a fresh instance, rather than
  waiting for uncancellable device work
- **AND** the stop grace exceeds the configured inference deadline for the
  supplied deployment settings
- **Proved by:** the deployment-task integration evidence (timing and exit-code observation).
