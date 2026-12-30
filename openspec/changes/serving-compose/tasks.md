# Tasks

## Deployment

- [x] Add `compose.yaml` with the single-service image, environment file, host-local port, device and group mappings, named cache, health check, bounded logs, and stop grace period; verify the rendered configuration with `docker compose config`.
- [x] Add `.env.example` with the required settings, an uncommented empty token, and unused options commented out; verify the example against the server's configuration inputs and the rendered Compose configuration.
- [x] Add the root `.gitignore` exclusion for `.env` while keeping `.env.example` trackable; verify both paths with `git check-ignore --no-index`.
- [x] Add the README's Running with Compose section covering private file permissions, token generation before startup, host groups, start and health commands, local model engine selection, and deliberate cache removal; verify each documented command and scenario against the deployment.

## Archive

- [ ] Archive the completed change with the OpenSpec CLI, then run `bash scripts/openspec-validate.sh` and `uvx --from pre-commit pre-commit run --all-files`.
