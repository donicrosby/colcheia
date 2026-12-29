# audio-serving Specification — delta for detector-weights-remote-source

## Purpose

Define the voice-activity detector weights resolution: the grammar the
`VOICE_ACTIVITY_BASELINE_WEIGHTS` variable accepts, the default when unset,
the integrity model, and the startup behavior on fetch failure.

## ADDED Requirements

### Requirement: The detector weights resolve from a local path or a remote reference

The server SHALL resolve the voice-activity detector's weights from
`VOICE_ACTIVITY_BASELINE_WEIGHTS` (or `--detector-weights`), which SHALL
accept a local file path or a remote reference in one of three grammars. A
remote reference SHALL be fetched at startup before the detector is
constructed; a failed fetch SHALL exit the process and SHALL never fall back
to another file.

#### Scenario: A local path loads the detector from disk
- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is an existing file path
- **THEN** the server reads the file from disk and constructs the detector from its bytes

#### Scenario: A hub reference fetches the file from the HuggingFace Hub
- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is `org/name:file` and
  `VOICE_ACTIVITY_BASELINE_REVISION` is a full commit sha
- **THEN** the server fetches `file` from the hub repository `org/name` at
  the pinned revision and constructs the detector from its bytes

#### Scenario: A git reference fetches one file at one revision
- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is
  `git+https://host/repo#<commit>:<path>` with a full commit sha
- **THEN** the server shallow-fetches the repository at that commit and reads
  the blob at `<path>`, constructing the detector from its bytes

#### Scenario: A release reference fetches a release asset
- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is
  `release:<owner>/<repository>#<tag>:<asset>`
- **THEN** the server fetches the release asset named `<asset>` from the
  repository `<owner>/<repository>` at tag `<tag>` and constructs the detector
  from its bytes

#### Scenario: The default when both variables are unset is the measured file pinned to its upstream home
- **WHEN** both `VOICE_ACTIVITY_BASELINE_WEIGHTS` and
  `VOICE_ACTIVITY_BASELINE_REVISION` are unset
- **THEN** the server resolves the default: the ONNX asset bundled in
  faster-whisper 1.2.1 at `faster_whisper/assets/silero_vad_v6.onnx`, fetched
  from the repository at the pinned commit

#### Scenario: A fetch failure with no cached copy refuses startup
- **WHEN** a remote fetch has a transient failure with no cached copy, or a
  non-transient refusal (not found, unauthorized, forbidden)
- **THEN** the process exits non-zero with one log line naming the source,
  the revision and the failure, and no detector is constructed

### Requirement: The detector weights revision variable applies to the hub and git forms

The server SHALL read `VOICE_ACTIVITY_BASELINE_REVISION` (or
`--detector-revision`) as the revision for the hub and git forms. The variable
SHALL apply as `REVISION` applies to `MODEL`: unset settles the default's
pinned commit; `latest` for an operator-supplied hub reference without a pin.
The release form SHALL ignore the revision variable. A set-but-empty value
SHALL refuse startup, naming the variable.

#### Scenario: The revision variable pins a hub fetch
- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is a hub reference and
  `VOICE_ACTIVITY_BASELINE_REVISION` is a full commit sha
- **THEN** the fetch uses that commit sha, not the default branch

#### Scenario: An unset revision with the default weights uses the pinned commit
- **WHEN** both variables are unset
- **THEN** the fetch uses the pinned commit sha, not the tag name — the tag
  may move; the commit is the pin

#### Scenario: A set-but-empty revision variable refuses startup
- **WHEN** `VOICE_ACTIVITY_BASELINE_REVISION` is set to an empty string
- **THEN** startup refuses before any device opens, naming the variable

### Requirement: The detector weights carry no digest check — the reference is the anchor

The server SHALL NOT read a digest variable for the detector weights and SHALL
NOT compute a hash over the fetched bytes. A git reference at a commit is a
content address — the commit names its tree and the tree names the blob — so
the pinned commit is the file. A tag, a branch or a hub `latest` is a mutable
reference the operator chose; the bytes it serves are loaded as served.

#### Scenario: A commit-pinned git reference is the file's content address
- **WHEN** the git form's revision is a commit sha
- **THEN** the blob loaded is the one that commit's tree names at the path, and
  no digest is computed or compared

#### Scenario: A tag is the operator's accepted moving reference
- **WHEN** an operator names a tag in the git or release form, or `latest` or a
  branch on the hub
- **THEN** the bytes served at that reference are loaded as served, with no
  digest compared

### Requirement: The detector weights resolution is logged at startup

The server SHALL log one line at startup naming the detector weights
resolution: the source kind (local, hub, git, or release), the host (for git
and release), the repository, and the revision. A local path SHALL be logged
as "local" without the path — a path may carry a user name. The log line SHALL
never carry a URL with a userinfo part. The request log SHALL be unchanged.

#### Scenario: A local path is logged as local
- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is a local path
- **THEN** the startup log carries "local" for the detector weights source and
  names no path

#### Scenario: A remote reference is logged with its repository and revision
- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is a remote reference
- **THEN** the startup log carries the source kind, the host (for git and
  release), the repository, and the revision — never a URL with a userinfo part

#### Scenario: The request log carries no detector weights field
- **WHEN** any request is served
- **THEN** the request log line carries the metadata fields of the
  request-logging requirement and no detector weights field

### Requirement: Credentials in a git reference URL are accepted as git accepts them

The server SHALL accept a git reference URL with a userinfo part
(`https://user:token@host/owner/repo#commit:path`) and fetch with it as git
would; no separate credential variable or file is required. The startup line
SHALL carry the source kind, the repository and the revision only — never the
URL — so the credentials never reach the log. The release path calls the API
unauthenticated: a private release asset is a typed not-found. The hub path's
authentication is `hf-hub`'s (`HF_TOKEN`).

#### Scenario: A git URL with credentials fetches and nothing is logged of them
- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is `git+https://token@host/owner/repo#commit:path`
- **THEN** the blob is fetched with those credentials, and the startup line
  names the kind, the repository and the revision without the URL

#### Scenario: A private release asset is a typed not-found
- **WHEN** the release form names an asset the unauthenticated API cannot see
- **THEN** startup fails with the typed not-found error naming the release

### Requirement: The detector weights cache is read before the network, and served when the source is unreachable

A pinned source SHALL be cache-first. A moving source SHALL try the network
and fall back to the cache on a transient failure (as defined here). A refusal
SHALL NOT fall back. A local path SHALL NOT be cached; the hub form SHALL use
hf-hub's cache without a second copy.

A transient failure is a request that fails by timeout or connect error (DNS, connect, TLS, timeout), or a server response of 500, 502, 503 or 504 (`hf-hub-1.0.0/src/error.rs:337-358`, `is_transient`).

#### Scenario: A pinned git source starts with no network after one fetch

- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is a git reference at a commit
  sha, the file was successfully fetched and cached on a previous start, and
  that cached file still exists
- **THEN** the server loads the detector from the cache without making any
  network request

#### Scenario: A pinned release-at-a-tag source starts from cache

- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is a release reference at a
  tag, the release asset was successfully fetched and cached on a previous
  start, and that cached file still exists
- **THEN** the server loads the detector from the cache without any network
  request

#### Scenario: A branch source serves the cached copy when the host is unreachable

- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is a git reference at a branch,
  the host is unreachable due to a transient failure, and the cache holds a
  copy from an earlier fetch
- **THEN** the server loads the detector from the cached copy, and the
  startup log line names the source, the reference, and that the copy is
  cached

#### Scenario: A branch source serves the cached copy after a 503 response

- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is a git reference at a branch,
  the host responds with 503, and the cache holds a copy from an earlier start
- **THEN** the server loads the detector from the cached copy, and the
  startup log line names the source, the reference, and that the copy is
  cached

#### Scenario: A branch source with no cached copy refuses when the host is unreachable

- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is a git reference at a branch,
  the host is unreachable, and no cached copy exists
- **THEN** the server refuses startup with a typed error naming the source,
  the revision, and the connection failure

#### Scenario: A hub pinned-revision source uses the hub crate's cache

- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is a hub reference with
  `VOICE_ACTIVITY_BASELINE_REVISION` set to a commit sha, and hf-hub's
  own cache holds the file for that revision
- **THEN** the server loads the detector through hf-hub without any network
  request, and no second copy is written to this project's cache

#### Scenario: A hub latest source falls back to the hub crate's cache on connection failure

- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is a hub reference with
  `VOICE_ACTIVITY_BASELINE_REVISION` set to `latest`, the host is
  unreachable, and hf-hub's own cache holds a copy from an earlier fetch
- **THEN** the server loads the detector from hf-hub's cached copy, and the
  startup line names the hub source and reference; it reports the copy as
  fetched because the hf-hub delegation returns bytes without identifying
  whether they came from its cache or the network

#### Scenario: A hub refusal does not fall back

- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is a hub reference
  naming a file or revision the hub reports as not found, unauthorized, or
  forbidden
- **THEN** the server refuses startup with the typed error, even when a
  stale cached copy exists for a different file or revision

#### Scenario: A local path is never cached

- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is a local path
- **THEN** the server reads the file directly from disk; no cache directory
  is written and no cache lookup is made
