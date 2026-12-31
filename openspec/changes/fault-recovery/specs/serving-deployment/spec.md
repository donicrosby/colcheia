# serving-deployment Delta

## MODIFIED Requirements

### Requirement: Compose configuration supplies the serving service

The deployment SHALL provide a serving service using the tagged published image,
an environment file, host-local port publication, device access, a named cache
volume, a health check, bounded logs, and a stop grace period. The deployment
SHALL also provide the scoped healer service.

#### Scenario: Rendering with an empty token
- **WHEN** an operator copies the example configuration to `.env`, leaves `COLCHEIA_API_TOKEN` empty, and runs `docker compose config` with the required image tag and host group IDs set
- **THEN** Compose renders the configuration without requiring a non-empty token; the server, not Compose interpolation, enforces authentication at startup
- **AND** the service uses `env_file`, not an `environment` map that sets omitted optional variables to empty values
- **AND** the server binds `0.0.0.0:8000` inside the container and publishes port 8000 on host loopback only
- **AND** the ROCm device mappings and numeric host video and render group IDs are supplied, with the default seccomp profile retained
- **AND** one named cache volume, a `/health` probe, bounded log rotation, and an eleven-minute stop grace period are configured
- **Proved by:** `docker compose config` and inspection of `compose.yaml` and `.env.example`.

## ADDED Requirements

### Requirement: An unhealthy serving container is restarted

The Compose deployment SHALL run a separate, label-scoped healer that restarts
only unhealthy containers for the serving service and gives their in-flight
requests the configured bounded drain interval.

#### Scenario: A latched serving engine is replaced
- **WHEN** a previously healthy serving container latches an engine fault and `/health` fails repeatedly
- **THEN** Docker marks the container unhealthy and, while the healer and Docker daemon are available, the healer requests its restart without operator intervention
- **AND** the restart sends the termination signal, allows the configured stop grace, and starts a fresh engine whose `/ready` remains 503 until the engine is ready
- **AND** after a prior successful health check, the nominal detection time is 90 s for immediate responses, or up to 105 s allowing the healthcheck timeouts and timely Docker scheduling

#### Scenario: The healer respects health and scope
- **WHEN** a serving container is starting or healthy, or another container is unhealthy without the serving label
- **THEN** the healer does not restart that container
- **AND** only the serving service carries the healer's selector label in the deployment

#### Scenario: The deployment is rendered for automatic updates
- **WHEN** an operator renders the deployment
- **THEN** the healer has no network access, uses a version-tagged, digest-pinned image, and has read-write access to the Docker socket
- **AND** its restart stop timeout is 660 s and its API request timeout is 690 s
- **AND** Dependabot monitors the root Compose file for image-version updates

#### Scenario: Drain exceeds the permitted grace
- **WHEN** a terminated container does not exit within its stop grace
- **THEN** Docker may forcibly stop it and start a fresh instance, rather than waiting for uncancellable device work
- **AND** the stop grace exceeds the configured inference deadline for the supplied deployment settings
