# Serving With Compose

## Why

Running the published serving image requires coordinating its configuration,
accelerator access, authentication, and persistent model cache. A Compose
configuration gives an operator one documented way to start and maintain the
service without building an image locally.

## What Changes

- Define one service using the published image and a required image tag. Pass
  its settings through an `env_file`; provide an example containing the needed
  settings while leaving optional settings commented out.
- Bind the server to `0.0.0.0:8000` in the container and publish port 8000 on
  host loopback. Require an operator-generated bearer token before startup.
- Pass the ROCm compute and graphics devices and the host's numeric video and
  render group IDs to the container. Keep the default seccomp profile; AMD's
  ROCm installation guide for version 6.4.0 describes device passthrough and
  lists the unconfined profile as optional.
- Persist the model hub cache in one named volume. Configure the `/health`
  check, bounded log rotation, and an eleven-minute stop grace period longer
  than the default inference deadline.
- Document startup, configuration, health, model selection, and explicit cache
  removal, including restrictive permissions for the token file.

## Capabilities

### New Capabilities

- `serving-deployment`: operator configuration and lifecycle of the Compose
  deployment of the serving image.

### Modified Capabilities

None.

## Impact

The change affects `compose.yaml`, `.env.example`, the root `.gitignore`, and
the README's Running with Compose section. The deployment uses the existing serving image and server
configuration; it adds no server endpoint or application dependency. Other
backends and deployment methods remain available and unchanged.

## Non-Goals

- Changing server authentication, inference, model loading, or health semantics.
- Building or publishing the image, provisioning a host driver, or managing a
  remotely exposed reverse proxy.
