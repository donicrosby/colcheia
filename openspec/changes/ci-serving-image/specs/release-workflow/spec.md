# Spec Delta

## Purpose

Defines the GitHub Actions release workflow triggered by a `v*` tag push. The
workflow verifies tag-manifest agreement, builds and publishes a versioned
image, generates a software bill of materials, and creates a GitHub Release
with auto-generated notes.

## ADDED Requirements

### Requirement: A tag push triggers the release workflow

A GitHub Actions workflow SHALL run when a `v*` tag is pushed to the
repository. The workflow SHALL be the only way a release starts: no manual
workflow dispatch, no release created by hand.

#### Scenario: A `v*` tag push triggers the release

- **WHEN** a tag matching `v*` is pushed to the repository
- **THEN** the release workflow runs on a GitHub-hosted runner.

#### Scenario: A push without a `v*` tag does not trigger the release

- **WHEN** a branch or a non-`v*` tag is pushed
- **THEN** the release workflow does not run.

Proved-by: the `on: push: tags: ['v*']` trigger in `.github/workflows/release.yml`.

### Requirement: The tag version must agree with the manifest

Before any image is built, the release workflow SHALL read the workspace
`version` from `[workspace.package]` in the root `Cargo.toml` at the tagged
commit through `cargo metadata --no-deps --format-version 1`. The tag's version
(stripped of the `v` prefix) SHALL equal that value. A disagreement SHALL fail
the workflow, and the failure message SHALL name both the tag's version and the
manifest's version.

#### Scenario: The tag agrees with the manifest

- **WHEN** the tag is `v0.1.0` and `cargo metadata --no-deps --format-version 1`
  prints `"version": "0.1.0"` for every workspace member
- **THEN** the version check passes and the workflow proceeds.

#### Scenario: The tag disagrees with the manifest

- **WHEN** the tag is `v0.2.0` and `cargo metadata --no-deps --format-version 1`
  prints `"version": "0.1.0"`
- **THEN** the workflow fails before any image is built, and the failure names
  both `0.2.0` (tag) and `0.1.0` (manifest).

Proved-by: a step that runs `cargo metadata --no-deps --format-version 1` and
verifies that every workspace member's `version` field equals
`github.ref_name` stripped of the `v` prefix; a dry run against a
mismatched tag proven failing.

### Requirement: The release image reuses the same Dockerfile

The release workflow SHALL build the image from the same `docker/serving/Dockerfile`
as the branch publish workflow. A second build definition SHALL NOT exist.

#### Scenario: The release image is built from the same Dockerfile

- **WHEN** the release workflow builds the image
- **THEN** the build step uses the same `docker/serving/Dockerfile` as the
  branch publish workflow, and the repository carries one Dockerfile for the
  serving image.

Proved-by: `docker/serving/Dockerfile` is the single source; both workflows
reference it.

### Requirement: The tagged image carries the version

The release workflow SHALL publish the image to `ghcr.io/donicrosby/colcheia`
tagged with `v<version>`, where `<version>` is the tag's version. The workflow
SHALL NOT publish a `latest` tag or a floating tag. The image SHALL carry a
BuildKit provenance attestation (`provenance: mode=max`). A GitHub artifact
attestation, generated after the push, SHALL be bound to the image's digest. A
software bill of materials SHALL be attached to the release.

#### Scenario: A versioned image is published

- **WHEN** the tag `v0.1.0` is pushed and the version check passes
- **THEN** the image `ghcr.io/donicrosby/colcheia:v0.1.0` is published with a
  BuildKit provenance attestation
- **AND** `actions/attest-build-provenance` attests the pushed image, bound to
  the build step's `digest` output, with `push-to-registry: true`, and the
  attestation URL is linked from the release notes
- **AND** a software bill of materials is attached to the GitHub Release

#### Scenario: No floating tag is published

- **WHEN** the release workflow runs
- **THEN** only the `v<version>` tag is pushed; no `latest` or `v1`-style
  floating tag is published.

Proved-by: the `docker/build-push-action` step with `tags:
ghcr.io/donicrosby/colcheia:v${{ steps.version.outputs.version }}`,
`provenance: mode=max`, and `sbom: true`; the `actions/attest-build-provenance`
step after the push, bound to the build step's `digest` output; the SBOM file
uploaded as a release asset. The absence of a `latest` or floating tag is
visible in the workflow's `tags` input (one tag, the version).

### Requirement: The tagged commit must be reachable from the default branch

The release workflow SHALL verify that the tagged commit is reachable from the
default branch. A tag on a fork or a branch that diverged from the default
branch SHALL fail the workflow before any image is built.

#### Scenario: The tagged commit is on the default branch

- **WHEN** the tagged commit is an ancestor of the default branch (`git
  merge-base --is-ancestor`)
- **THEN** the reachability check passes and the workflow proceeds.

#### Scenario: The tagged commit is not on the default branch

- **WHEN** the tagged commit is not reachable from the default branch
- **THEN** the workflow fails before any image is built, and the failure names
  the tagged commit and the default branch.

Proved-by: a step that runs `git merge-base --is-ancestor $GITHUB_SHA
origin/<default-branch>`; the workflow fetches the default branch before the
check.

### Requirement: A GitHub Release is created with auto-generated notes

The release workflow SHALL create a GitHub Release for the tag. The release
SHALL be titled with the version and the release's name. The release notes
SHALL be generated by GitHub's release notes feature through
`softprops/action-gh-release` with `generate_release_notes: true` and the
previous tag set as the comparison base.

#### Scenario: A GitHub Release is created

- **WHEN** the image has been published, attested, and the SBOM generated
- **THEN** a GitHub Release is created for the tag, titled with the version and
  the release's name, with auto-generated notes listing the merged pull
  requests, new contributors, a compare link since the previous tag, and the
  attestation URL from the attest step's output.

Proved-by: the `softprops/action-gh-release@v3` step with
`generate_release_notes: true`, `previous_tag` set to the previous release tag,
`tag_name: ${{ github.ref_name }}`, and the SBOM uploaded as a release asset
with `files`.

### Requirement: The release workflow runs with least privilege

The workflow SHALL declare `permissions: contents: read` at the top level. The
release job SHALL declare exactly: `contents: write`, `packages: write`,
`id-token: write`, `attestations: write`, and `artifact-metadata: write`.
The checkout action SHALL carry `persist-credentials: false`. Every
other job SHALL keep `contents: read` and grant nothing else.

#### Scenario: The workflow permissions are minimal

- **WHEN** the release workflow is read
- **THEN** it declares `permissions: contents: read` at the top level; the
  release job declares `contents: write`, `packages: write`, `id-token: write`,
  `attestations: write`, and `artifact-metadata: write`; the checkout step
  carries `persist-credentials: false`; and no other permission is granted.

Proved-by: `contents: write` → the `softprops/action-gh-release` step creates
the GitHub Release and uploads assets (VERIFIED at
https://github.com/softprops/action-gh-release/blob/v3/README.md, the
Permissions section: "This Action requires the following permissions on the
GitHub integration token: `contents: write`"). `packages: write` → the
`docker/build-push-action` step pushes the image to the container registry
(VERIFIED at https://github.com/docker/build-push-action/blob/v6/README.md, the
`push` input: "Push is a shorthand for `--output=type=registry`").
`id-token: write` → the `actions/attest-build-provenance` step mints the OIDC
token for the Sigstore signing certificate (VERIFIED at
https://github.com/actions/attest/blob/508db95dd578ae2727ebd6217d5ba78e4fbda05d/README.md:
"The `id-token` permission gives the action the ability to mint the OIDC token
necessary to request a Sigstore signing certificate."). `attestations: write` →
the `actions/attest-build-provenance` step persists the attestation (VERIFIED at
https://github.com/actions/attest/blob/508db95dd578ae2727ebd6217d5ba78e4fbda05d/README.md:
"The `attestations` permission is necessary to persist the attestation.").
`artifact-metadata: write` → the `actions/attest-build-provenance` step creates
the artifact storage record (VERIFIED at
https://github.com/actions/attest/blob/508db95dd578ae2727ebd6217d5ba78e4fbda05d/README.md:
"The `artifact-metadata` permission is necessary to create the artifact storage
record."). The `actions/attest-build-provenance` action at v4.2.2 is "a wrapper
on top of `actions/attest`" (VERIFIED at
https://github.com/actions/attest-build-provenance/blob/v4.2.2/README.md); the
wrapper's `action.yml` at v4.2.2 delegates to `actions/attest@508db95d…`
(VERIFIED at
https://github.com/actions/attest-build-provenance/blob/v4.2.2/action.yml:95).
The gate for "no other permission is granted" is: the generated workflow
YAML's `permissions:` block on the release job contains exactly these five
keys and no others (proven by `yq '.jobs.release.permissions | keys | sort'
.github/workflows/release.yml` printing `[attestations, artifact-metadata,
contents, id-token, packages]` and nothing else).

### Requirement: The release procedure is documented in the README

The README SHALL carry a `## Release` section that describes the procedure:
bump the workspace version in the root `Cargo.toml` by pull request, tag
`v<version>` at the merged commit on the default branch, push the tag, and read
the workflow's result. The section SHALL be evergreen: no version numbers in
the procedure, no dates, no digests.

#### Scenario: A reader learns the release procedure from the README

- **WHEN** the README is read
- **THEN** the `## Release` section states the steps to cut a release —
  version bump, tag, push, verify — without naming a specific version or date.

Proved-by: the `## Release` section of `README.md`, reviewed for evergreen
content.
