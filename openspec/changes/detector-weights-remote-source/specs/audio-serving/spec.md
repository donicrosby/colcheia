# audio-serving Specification — delta for detector-weights-remote-source

## Purpose

Define the voice-activity detector weights resolution: the grammar the
`VOICE_ACTIVITY_BASELINE_WEIGHTS` variable accepts, the default when unset,
the integrity check, and the startup behavior on fetch failure.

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
  from the repository at the pinned commit, with its sha256 checked against
  the recorded hash; a mismatch refuses startup

#### Scenario: A fetch failure refuses startup, never falls back
- **WHEN** a remote fetch fails for any reason — unreachable host, missing
  revision, missing file, hash mismatch, network timeout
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

### Requirement: The detector weights sha256 variable adds an integrity check

The server SHALL read `VOICE_ACTIVITY_BASELINE_WEIGHTS_SHA256` as an optional
sha256 hex digest. When set, the server SHALL compute the sha256 of the fetched
bytes and SHALL compare it to the digest in constant time; a mismatch SHALL
refuse startup naming both hashes. A set-but-empty value SHALL refuse startup,
naming the variable. The default weights SHALL carry a hard-coded sha256
checked on every fetch regardless of the variable.

#### Scenario: A matching sha256 passes the integrity check
- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS_SHA256` is set and matches the
  fetched bytes' sha256
- **THEN** the detector is constructed from the bytes

#### Scenario: A mismatching sha256 refuses startup
- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS_SHA256` is set and does not match
  the fetched bytes' sha256
- **THEN** startup refuses naming the expected and the computed hash

#### Scenario: The default weights carry a hard-coded sha256 checked on every fetch
- **WHEN** both `VOICE_ACTIVITY_BASELINE_WEIGHTS` and
  `VOICE_ACTIVITY_BASELINE_WEIGHTS_SHA256` are unset
- **THEN** the default weights' sha256 is still checked; a mismatch refuses
  startup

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

### Requirement: Credentials in remote reference URLs refuse startup

The server SHALL refuse startup when a git reference URL contains embedded
credentials (a userinfo part in the authority — `user:password@` or
`token@`). The refusal SHALL be a typed error naming the reason; the URL SHALL
never be logged. The git and release paths support public sources only; a
private reference is the local path's job. The hub path's authentication is
through `HF_TOKEN`, read by `hf-hub` from the environment — never from the URL.

#### Scenario: A git URL with userinfo refuses startup
- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is `git+https://token@host/repo#commit:path`
- **THEN** startup refuses with an error naming the credential-in-URL reason,
  and the URL is not logged

#### Scenario: A git URL without userinfo starts normally
- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is `git+https://host/repo#commit:path`
- **THEN** the server starts and fetches the blob
