# Spec Delta

## Purpose

Defines the multi-stage Docker image that packages the audio server binary for
publication on the GitHub Container Registry, with pinned base images and
build-provenance attestation.

## ADDED Requirements

### Requirement: The serving image is a multi-stage build

The serving image SHALL be a multi-stage Docker build. The build stage SHALL
carry the toolchain, the sources and the build tree. The final stage SHALL
carry only the runtime userspace the binary links against, a non-root user and
the binary. No toolchain, source tree, build directory or package cache SHALL
ship in the final image.

#### Scenario: The build stage compiles the binary

- **WHEN** the Dockerfile is read
- **THEN** a build stage named `builder` carries the Rust toolchain, copies the
  workspace sources, and runs `cargo build` for the audio server binary; a
  final stage copies only the compiled binary and the ROCm runtime libraries
  into a minimal base image with a non-root user.

### Requirement: The serving image is published to GHCR on pushes to the default branch

The serving image SHALL be published to `ghcr.io/donicrosby/colcheia` on every
push to the default branch. Tags SHALL be the short sha and the branch name;
no `latest` tag SHALL be pushed. Base images SHALL be pinned by digest. Build
provenance SHALL be attested by the build action.

#### Scenario: A push to the default branch publishes the image

- **WHEN** a commit is pushed to the default branch
- **THEN** a GitHub Actions workflow builds the serving image and pushes it to
  GHCR tagged with the short sha and the branch name, and the build action
  attests provenance.

### Requirement: A person can run the pulled image

A person who pulls the published image SHALL be able to run it with
`COLCHEIA_API_TOKEN` set and a checkpoint path and receive a transcript. The
README SHALL state how.

#### Scenario: The README states the run command

- **WHEN** a person reads the README
- **THEN** it states the `docker run` command, the environment variables
  (`COLCHEIA_API_TOKEN`, the checkpoint path), and the flags the audio server
  accepts.

### Requirement: The image's size is recorded in the build evidence

The image's size beside its base's size SHALL be recorded in the build's
evidence, never in a document.

#### Scenario: The build log records the size

- **WHEN** the image is built
- **THEN** the build evidence records the final image size and the base image
  size; neither appears in a committed document.

### Requirement: The final stage carries the system CA bundle

The final stage SHALL carry the distribution's CA bundle at
`/etc/ssl/certs/ca-certificates.crt`. The running container SHALL have
`/etc/ssl/certs/ca-certificates.crt` present. The executor's fetch clients —
gix's HTTP transport, the hub client and the release client — load
the system root store through `rustls-native-certs` and SHALL complete an
HTTPS handshake with a public remote host.

#### Scenario: CA bundle present

- **WHEN** the final image is inspected
- **THEN** `/etc/ssl/certs/ca-certificates.crt` exists.

#### Scenario: HTTPS fetch succeeds

- **WHEN** an HTTPS fetch of a public git remote is made from the running
  container
- **THEN** the handshake completes successfully.

#### Scenario: Image size impact

- **WHEN** the image is built with the `ca-certificates` package installed
- **THEN** the image's size grows by under one megabyte relative to the
  image without the package.
