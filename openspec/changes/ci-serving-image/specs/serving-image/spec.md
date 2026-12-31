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

### Requirement: The build cache is a separate GHCR package

The publish and release workflows SHALL write a Docker Buildx layer cache to
`ghcr.io/donicrosby/colcheia-buildcache` and read from it on every image build.

#### Scenario: A first publish populates the cache

- **WHEN** the publish workflow runs for the first time after the cache
  configuration is deployed
- **THEN** the build-push-action step writes every stage's layers to the cache
  package with `cache-to: type=registry,mode=max`
- **AND** the cache package exists as a separate GHCR container package, never
  referenced by any pull of the serving image

#### Scenario: A publish on a source-only change reuses the cache

- **WHEN** the publish workflow runs on a commit that changes workspace source
  files but does not change `Cargo.lock`, the toolchain or any `Cargo.toml`
- **THEN** the build-push-action step reads the builder base layers, the
  toolchain layer and the dependency compilation layer from the cache package
- **AND** only the workspace crate compilation and the final binary stages
  execute, producing the serving image
- **AND** the build log shows `CACHED` for the base and dependency compilation
  stages, and `BUILD` for the source compilation stage

#### Scenario: A publish on a dependency change rebuilds the dependency stage

- **WHEN** the publish workflow runs on a commit that changes `Cargo.lock`
- **THEN** the dependency compilation step recompiles the workspace's
  dependencies from the changed lockfile
- **AND** the build-push-action writes the new dependency layer to the cache
  package
- **AND** the base layers and the toolchain layer are still read from the cache

#### Scenario: A failed publish leaves the cache intact

- **WHEN** a publish run fails after the cache write step has written new layers
- **THEN** the previous cache layers remain in the cache package
- **AND** the previous serving image tag is still pullable
- **AND** the next publish reads the cache layers from the package regardless of
  the failed run
- **AND** no cleanup action deletes cache layers younger than the retention
  window, irrespective of what publish run wrote them

#### Scenario: The cache is never a runtime dependency of the serving image

- **WHEN** the serving image is pulled and run
- **THEN** the cache package is not referenced in any layer of the serving image
- **AND** no pull of the serving image fetches the cache package's manifests
- **AND** the cache package is listed separately in the container registry

### Requirement: The Dockerfile has a dependency-compilation stage with cargo chef

The serving Dockerfile SHALL compile the workspace's dependencies in a stage of
their own, before the source files are copied, using `cargo chef` so that a
commit that changes no dependency reuses the compiled dependencies.

#### Scenario: A source-only commit reuses the compiled dependency stage

- **WHEN** a publish is run on a commit that changes source files but not
  `Cargo.lock`, `Cargo.toml`, the workspace member manifests or the toolchain
- **THEN** the `cargo chef cook` layer is a cache hit, and the compiled
  dependencies are reused by the builder stage
- **AND** only the workspace crates are recompiled in the builder stage
- **AND** the final binary is produced from the recompiled workspace crates

#### Scenario: A dependency change rebuilds the dependency stage

- **WHEN** a publish is run on a commit that changes `Cargo.lock`
- **THEN** `cargo chef prepare` produces a recipe whose content hash differs
  from the cached one
- **AND** `cargo chef cook --release` recompiles every dependency
- **AND** the builder stage uses the newly compiled dependencies

#### Scenario: The Dockerfile uses cargo-chef stages

- **WHEN** the Dockerfile is read
- **THEN** it contains a stage that installs `cargo-chef` for the active
  toolchain
- **AND** it contains a `planner` stage that copies the workspace's manifests
  and runs `cargo chef prepare` to produce a recipe file
- **AND** it contains a `cacher` stage that copies the recipe and runs
  `cargo chef cook --release` to compile the dependencies
- **AND** the `builder` stage copies the compiled `target/` directory and the
  cargo registry cache from the `cacher` stage, then compiles the workspace
  crates with `cargo build --release --locked --offline`

### Requirement: The build cache has a retention rule

The cache package SHALL prune manifests older than 14 days so that storage cost
is bounded.

#### Scenario: A scheduled action prunes old cache manifests

- **WHEN** a scheduled GitHub Action runs daily
- **THEN** it lists the versions of the `colcheia-buildcache` container package
  through the GitHub REST API
- **AND** it deletes versions whose last-updated timestamp is older than 14 days
- **AND** versions younger than 14 days are not touched
- **AND** a failed prune attempt does not delete the wrong version and does not
  block cache writes

#### Scenario: A manual prune is available

- **WHEN** the package's settings page on GitHub is visited
- **THEN** a maintainer can delete individual versions through the web interface
- **AND** the action is reversible only by re-running a publish
