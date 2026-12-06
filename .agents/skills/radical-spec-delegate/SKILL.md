---
name: radical-spec-delegate
description: >-
  Delegate code edits, multi-file implementations, refactors, boilerplate
  generation, and test-fix loops to the local ollama-worker MCP server using a
  self-contained Radical Spec while keeping the cloud agent focused on
  architecture and diff review.
---

# Radical Spec Delegation Workflow

Act strictly as **Principal Architect & Diff Reviewer**. Preserve cloud model quota by offloading execution loops to the local `ollama-worker` MCP server (tool names may appear directly or namespaced under `ollama-worker`, depending on your MCP client).

## When to Execute Directly vs. Delegate

- **Handle in the cloud:** Pure Q&A, architecture/design decisions, code review, or tiny edits (<10 lines in a single file).
- **Delegate to `ollama-worker`:** New modules, feature implementations, multi-file refactors, boilerplate generation, unit-test authoring, and iterative test-fix loops.

## Delegation Procedure

1. **Inspect Host Capacity & Local Inventory First:**
   On an unfamiliar host (or at the start of a session), call `get_worker_scaling_profile` and `list_local_ollama_models` first to inspect:
   - `effective_memory_gb`, `max_parallel_workers`, detected tier, and any hardware warnings (for example, non-unified hosts with no detected GPU falling back to system RAM).
   - Installed models and their `[fits]` vs `[may spill to CPU]` budget annotations.
   - **Model selection rule:** Pick the strongest installed `tools`-capable model marked `[fits]` for `effective_memory_gb` (leaving ~25–30% KV-cache headroom), or omit `model` (`model=""`) when `OLLAMA_WORKER_MODEL` is unset so `ollama-worker` automatically selects the largest installed tool-capable model that fits comfortably.

2. **Gather Minimal Context Only:**
   Read only the minimal interface definitions, type signatures, or file headers needed to specify the task accurately. Do not stream entire implementation files into cloud context unless required for architectural decisions.

3. **Author a Self-Contained Radical Spec:**
   Include every section below so the local worker can execute autonomously without follow-up questions:
   - **Objective:** Clear statement of the desired behavior or fix.
   - **Exact File Scope & Do-Not-Touch List:** Explicit list of files to create/edit and files/directories that must remain untouched.
   - **Contracts & Invariants:** Exact function/class signatures, types, error-handling expectations, and edge cases.
   - **Ordered Step-by-Step Plan:** Sequential, concrete implementation steps.
   - **Exact Verification Command:** Exact command the local worker should run (e.g., `pytest tests/test_foo.py -q`) and expected pass condition.
   - **Concise Return Format:** Ask for a brief summary of files changed, commands run, and verification output.

4. **Invoke the Local Worker:**
   - **Fast or large-GPU hosts on short micro-specs (`<= 4` turns, well under the ~3-minute MCP call ceiling):** Call synchronous `delegate_coding_task` with `spec`, `workspace_path`, and optional `model` (leave empty to auto-select), `disable_thinking`, `idle_timeout_seconds`, and `max_wall_seconds`.
   - **Slow reasoning models or multi-step specs:** Use the timeout-proof async job workflow so MCP's ~3-minute call ceiling never cancels an active run:
     1. Call `start_coding_task` (`spec`, `workspace_path`, optional `model`, `disable_thinking`, `idle_timeout_seconds`, `max_wall_seconds`) to receive a `job_id` immediately.
     2. Poll `check_coding_task(job_id=..., wait_seconds=30)` to inspect live progress (`phase`, `idle`, `chunks`, `thinking_chunks`, `tool_calls`, `turns`, `last_tool`) until `status=completed` (or `tool_call_error` / `timeout` / `error`).
     3. Call `cancel_coding_task(job_id=...)` to abort early (force-stops the underlying harness subprocess and confirms `status=cancelled` once the worker slot is released, or `status=cancelling` while still unwinding).

5. **Verify via Diff, Not Full File Reads:**
   Inspect `git status` and `git diff` (plus run the verification command if needed) rather than re-reading entire modified files in the cloud. If fixes are needed, send a concise, targeted follow-up Radical Spec back to `ollama-worker`.

## If `ollama-worker` or Ollama Is Not Active

- **`ollama-worker` MCP tools are missing:** `ollama-worker` runs as a **STDIO** MCP server spawned automatically by your MCP client (Antigravity, Codex CLI, Claude Code, Cursor, Claude Desktop, etc.) from its configured MCP server list. Do **not** launch `server.py` manually in a terminal or background shell (a separate process cannot attach to your client's STDIO pipe). Instead, update or reload your client's MCP configuration (for example: **Installed MCP Servers > Refresh** or `/mcp` in Antigravity, restarting/reloading Cursor or Claude Desktop, or checking `codex mcp list` / `claude mcp list`).
- **Local Ollama daemon is unreachable (`http://localhost:11434`):** If `list_local_ollama_models` or `delegate_coding_task` reports Ollama is not running, start the Ollama daemon (`open -a Ollama` on macOS, or `ollama serve`) before retrying.

## Dynamic Host Scaling, Overrides & Parallel Subagents

- **Budget & KV-cache headroom:** Never delegate to a model marked `[may spill to CPU]` when a fitting `tools`-capable model is available. Leave ~25–30% of `effective_memory_gb` free for KV cache and runtime overhead, especially on `<= 16 GB` hosts (`max_parallel_workers=1`, `OLLAMA_CONTEXT_LENGTH=16384`).
- **Watchdogs & thinking controls:** Use `disable_thinking=True` (or `OLLAMA_WORKER_DISABLE_THINKING=1`) when verbose reasoning burns budget without improving tool calls, and tune `idle_timeout_seconds` / `max_wall_seconds` (or `OLLAMA_WORKER_IDLE_TIMEOUT_SECONDS`, `OLLAMA_WORKER_SYNC_MAX_WALL_SECONDS`, `OLLAMA_WORKER_MAX_WALL_SECONDS`) when running slower models.
- **Parallel subagents & KV-cache multiplication:** `OLLAMA_NUM_PARALLEL=N` allocates `N`x KV cache upfront. Only scale concurrency when `effective_memory_gb` comfortably holds model weights + `N`x KV cache, and keep concurrent subagents on the **same** model tag (`OLLAMA_MAX_LOADED_MODELS=1` on tighter hosts) to avoid weight eviction/thrashing.
- **Isolate parallel edits:** Never run two parallel coding tasks against overlapping files in the same workspace. Assign strictly disjoint file scopes or separate `git worktree` paths (the worker slot gate emits a collision warning when concurrent tasks share a workspace).
- **Host & local experimentation overrides:** Tune scaling or experiment per machine without dirtying git using git-ignored `ollama-worker/.env.local` or `ollama-worker/worker.local.json`, or via `OLLAMA_WORKER_*` env vars / `./install_plugin.sh` flags (`--max-parallel`, `--max-cores`, `--memory-gb`, `--context-length`, `--model`, `--parallel-model`, `--disable-thinking`, `--idle-timeout`, `--sync-max-wall`, `--max-wall`, `--tune-ollama`). Explicit env vars, client MCP `env` blocks, and CLI args take precedence over local override files.
- **Tool-calling required:** Agentic delegation requires reliable structured `tool_calls` support. Avoid embedding models (`nomic-embed-text`, `bge-m3`, `all-minilm`), completion-only models (`gemma2:9b`), or models that repeatedly emit unexecuted raw JSON blocks or leaked template tokens (`status=tool_call_error`).
- **Custom context `Modelfile` (optional example):** If you want a custom 32K-context model variant, `examples/gemma4-32k/Modelfile` is included as an optional example implementation—not a mandatory default.
