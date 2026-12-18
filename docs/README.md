# Architecture & Operations Notes

## Design Goals

1. **Zero credential handling**: Neither `codex` nor `agy` credentials are read, decrypted, refreshed, or logged by this server.
2. **Strict per-request isolation**:
   - Every CLI call runs inside a fresh temporary working directory (`tempfile.mkdtemp`).
   - `codex exec` runs with `--ignore-user-config --ignore-rules --skip-git-repo-check --ephemeral --sandbox read-only --json` and disables all unrelated feature flags (only `image_generation` is enabled during image calls).
   - Generated Codex images are loaded exclusively from `$CODEX_HOME/generated_images/<sanitized_thread_id>/` (with `<cwd>/generated_images/` as a forward-compatible fallback), validated via `Path.is_relative_to`, and deleted in `finally`.
   - `agy` runs headless with `--disable-slash-commands`, a per-request log file inside the temp working directory, real-time quota interception on diagnostic streams, and early termination once a Pillow-valid handoff image appears.
3. **Predictable failover**:
   - Only `ProviderQuotaExceededError` enters cooldown and advances to the next provider.
   - Non-quota failures (timeouts, auth failures, invalid input, missing binaries, corrupt images) are returned directly as OpenAI-formatted JSON errors (`{"error": {...}}`).
   - For SSE streaming (`/v1/chat/completions` with `stream=true`), failover applies before the first content chunk is emitted; once streaming starts, mid-stream errors are emitted as an SSE error payload followed by `data: [DONE]`.

## Docker Notes

The included `Dockerfile` packages the Python API server only. Because official `codex` and `agy` CLI binaries and their login sessions are managed by the host, you typically mount:
- Your `CODEX_HOME` directory (e.g. `~/.codex:/root/.codex`) if using Codex inside the container (and install `@openai/codex` in the image or mount the binary).
- Set `API_KEY` when binding `HOST=0.0.0.0` inside Docker.
