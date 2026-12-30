# Serving With Compose Design

## Context

VERIFIED: `Config::ensure_authenticated_if_exposed` in
`crates/colcheia-audio-server/src/config.rs` rejects a non-loopback bind when
no token is configured. `Config::parse_args` obtains the token using
`read_variable`, which treats both an unset token and an empty token as absent.
The startup path performs the exposure check before opening a listener.

The deployment is an optional ROCm-specific use of the published serving image;
it does not restrict the server's other runtimes or deployment methods. Its
host must provide a compatible driver and the container runtime.

## Goals / Non-Goals

**Goals:** Provide a single-service deployment with an explicit image tag,
operator-owned configuration and secret, host-local publication, device access,
persistent cache, health check, and bounded shutdown and logging settings.

**Non-Goals:** Change server behavior, publish an image, provision drivers,
automatically expose the service remotely, or create a general multi-backend
orchestration system.

## Decisions

### Token and exposure

VERIFIED: `Config::ensure_authenticated_if_exposed` rejects the container's
`0.0.0.0:8000` bind without a token even when the published host port uses
loopback. The example shall leave `COLCHEIA_API_TOKEN` present but empty: each
operator must supply a secret rather than sharing a committed one. The README
shall direct the operator to copy the file, restrict it with `chmod 600 .env`,
and generate and insert a strong token before starting the service. An empty
token is passed through Compose and is refused by the server rather than by
Compose interpolation.

The service shall publish `127.0.0.1:8000:8000`, limiting the default host
publication to loopback. This is an additional exposure boundary, not a
replacement for authentication. An operator who deliberately publishes on
another interface remains responsible for securing remote access.

### Environment file

ASSUMED: Compose passes entries from `.env` via `env_file` without inventing
empty entries for omitted options; confirm with `docker compose config` on the
target Compose version. This avoids an `environment` map that would assign
empty values to optional numeric settings. VERIFIED: the server's
`read_limit` and limit validation reject an explicitly empty numeric setting,
whereas an unset setting uses its default. Optional settings remain commented
until selected, with the token as the deliberate empty exception.

### Device access and group IDs

VERIFIED: [AMD ROCm installation guide 6.4.0, Running ROCm Docker
containers](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-6.4.0/how-to/docker.html)
describes passing `/dev/kfd` and `/dev/dri` and identifies
`seccomp=unconfined` as optional. The deployment retains the default seccomp
profile, rather than weakening it for an optional configuration. Actual device
access depends on the host and has not been measured here.

ASSUMED: Device access requires the numeric video and render group IDs that
own the host device nodes. The example makes them explicit and the README asks
the operator to verify them on the host; names inside the image are not a
portable substitute. Confirm permissions on the target host.

### Cache and lifecycle

ASSUMED: A named volume mounted at the image user's home and selected with
`HF_HUB_CACHE` persists downloaded hub files across container replacement;
confirm reuse on the target runtime. `docker compose down --volumes` removes
the named cache volume as well as stopping the deployment; use it only when
intentionally resetting the cache. The next cold start must fetch missing hub
files again. A local model directory must already be accessible inside the
container and requires `ENGINE`.

ASSUMED: The `/health` probe reports the configured container health status once
it succeeds; it is not evidence of an inference request. Confirm the probe on a
running deployment. The health check allows a startup period for model loading.
Logs rotate with bounded file size and count. The eleven-minute stop grace
period exceeds the server's default ten-minute inference deadline; operators
who change that deadline must account for the configured grace period.

## Risks / Trade-offs

A token in `.env` is a local secret: the README requires restrictive file
permissions and the file must not be committed. Device access and hub downloads depend on
the host and external services. Deleting the volume intentionally discards its
cached contents. The health check, cache persistence, and full startup require a
real deployment to verify; configuration rendering alone does not prove them.
