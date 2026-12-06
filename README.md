# antigravity-ollama-worker

A ToS-safe local coding delegation **STDIO MCP server** for **Google Antigravity, Codex CLI / ChatGPT Desktop (Codex mode), Claude Code, Cursor, and Claude Desktop**. Backed by the `google-antigravity` Python SDK (`LocalOpenAIAgentConfig.lightweight()`) strictly as the local Ollama runner (no Antigravity IDE or cloud account required), with optional support for a custom `mcp-harness` runtime.

Your host coding agent writes a self-contained **Radical Spec** and delegates implementation, boilerplate, unit tests, and test-fix loops to a local **Ollama** model—auto-scaled to your host hardware and installed models—then verifies the result via `git diff`.

---

## Architecture

```text
MCP Client / Host Agent (Antigravity, Codex, Claude Code, Cursor, Claude Desktop)
   │  STDIO JSON-RPC 2.0
   ▼
ollama-worker/server.py
   ├── If `mcp_harness` is installed:
   │     MCPHarness + LoggingMiddleware + MetricsMiddleware + OllamaWorkerProvider(BaseProvider)
   └── Default fallback (zero extra deps):
         mcp.server.mcpserver.MCPServer (bundled with google-antigravity)
   │
   ├── @tool list_local_ollama_models (hardware fit annotations)
   ├── @tool get_worker_scaling_profile
   ├── @tool delegate_coding_task / start_coding_task / check_coding_task / cancel_coding_task
   │         └──► WorkerSlotGate ──► Agent(LocalOpenAIAgentConfig) ──► Ollama
   ├── @resource ollama://models (includes host_profile)
   ├── @prompt radical_spec
   ├── hardware.py (host profiling, local overrides, OLLAMA_WORKER_* config & fcntl slot gate)
   └── policies.py (policy.allow_all() + policy.deny("run_command", ...))
```

### Optional Bring-Your-Own Harness (`mcp-harness`)

`google-antigravity>=0.1.24` is the **only required dependency**—`server.py` falls back automatically to the standard `MCPServer` bundled with `google-antigravity`.

If you use a custom MCP runtime implementing the `mcp-harness` interface (`mcp_harness.providers.base.BaseProvider` with `@tool`/`@resource`/`@prompt` decorators, `mcp_harness.server.MCPHarness`, middleware hooks `use_logging()` / `use_metrics()`, and YAML config loading via `ollama-worker/harness.yml`), `server.py` automatically upgrades to `MCPHarness` when `mcp_harness` is importable in the virtual environment.

---

## Quick Start

1. **Create a virtual environment (Python >=3.10) & install dependencies:**
   ```zsh
   cd ollama-worker
   python3 -m venv .venv
   .venv/bin/python -m pip install --upgrade pip
   .venv/bin/python -m pip install google-antigravity
   ```
   *(Optional: if you have a local `mcp-harness` package, also install `pyyaml` and `pip install --no-deps -e /path/to/your-mcp-harness`.)*

2. **Ensure Ollama is running with a tool-capable model:**
   Pull any tool-capable Ollama model that fits your GPU VRAM / unified memory (for example `gemma4:latest` or `qwen3:8b`). If you leave `model=""` and `OLLAMA_WORKER_MODEL` unset, `ollama-worker` inspects `/api/tags` and `/api/show` and automatically selects the largest installed `tools`-capable model that fits `effective_memory_gb` with ~28% KV-cache headroom.

   If you want to create a custom 32K-context model variant as an optional example implementation (rather than a mandatory default), see [`examples/gemma4-32k/Modelfile`](examples/gemma4-32k/Modelfile):
   ```zsh
   ollama pull gemma4:latest
   ollama create gemma4-32k -f examples/gemma4-32k/Modelfile
   ollama list
   ```

3. **Run the verification suite:**
   ```zsh
   # Offline protocol, fallback, STDIO wire purity, and safety policy checks:
   ollama-worker/.venv/bin/python ollama-worker/test_worker.py --offline-only

   # Full smoke test including live Ollama agent execution:
   ollama-worker/.venv/bin/python ollama-worker/test_worker.py
   ```

4. **Connect to your MCP client:**
   - **Codex CLI / ChatGPT Desktop (Codex mode), Claude Code, Cursor, or Claude Desktop:** Print copy-paste snippets with your resolved local paths:
     ```zsh
     ./install_plugin.sh --print-client-configs
     ```
     See [Using with Other MCP Clients](#using-with-other-mcp-clients-codex-cli-claude-code-cursor-claude-desktop) below for client-specific setup commands and GUI environment notes.
   - **Google Antigravity (Recommended: Toggleable Plugin, Single Source of Truth):** Run the idempotent installer from the repo root to package `plugin/`, `.agents/`, and a host-tuned `mcp_config.json` into `~/.gemini/config/plugins/ollama-worker/`:
     ```zsh
     ./install_plugin.sh
     ```
     To customize parallelism/cores/memory or apply recommended Ollama daemon settings (`launchctl setenv` on macOS):
     ```zsh
     ./install_plugin.sh --max-cores 2 --max-parallel 2 --tune-ollama
     ```
     Re-run `./install_plugin.sh` after editing `.agents/skills/` or `.agents/rules/` to keep your global plugin synced without config drift. You can then enable or disable the entire bundle (MCP server, skill, and rule) from Antigravity's **Customizations** UI.

     *(Alternative standalone config: preview resolved JSON with `sed "s|/path/to/antigravity-ollama-worker|$PWD|g" ollama-worker/mcp_config.snippet.json` and merge it into `~/.gemini/config/mcp_config.json`.)*

### Dynamic Host Scaling, Overrides & Warnings

`ollama-worker/hardware.py` inspects the host OS (macOS, Linux, Windows), CPU performance cores, and unified memory or summed multi-GPU `nvidia-smi` VRAM to select safe defaults across five tiers (`compact-<=16gb`, `mid-24gb-36gb`, `high-48gb`, `high-64gb`, `ultra-96gb+`), enforced across STDIO subagents by `WorkerSlotGate` (`fcntl.flock` slot locks) and inspectable via `get_worker_scaling_profile` or `python3 ollama-worker/hardware.py --json`:

- **Inventory- & Budget-Aware Model Auto-Selection:** When `model=""` and `OLLAMA_WORKER_MODEL` is unset, `OllamaWorkerCore` queries Ollama `/api/tags` and `/api/show` to choose the largest installed `tools`-capable model fitting within `effective_memory_gb` (reserving ~28% headroom for KV cache). `list_local_ollama_models` annotates every installed model as `[fits]` vs `[may spill to CPU]`.
- **Customization flags (`./install_plugin.sh`) & env vars (`OLLAMA_WORKER_*`):**
  - `--max-parallel <N>` / `OLLAMA_WORKER_MAX_PARALLEL` — override max concurrent worker slots (`>= 1`)
  - `--max-cores <N>` / `OLLAMA_WORKER_MAX_CORES` — override detected performance cores and cap auto parallelism
  - `--memory-gb <GB>` / `OLLAMA_WORKER_MEMORY_GB` — override detected RAM/VRAM
  - `--context-length <N>` / `OLLAMA_WORKER_CONTEXT_LENGTH` — override `OLLAMA_CONTEXT_LENGTH` (`>= 4096`)
  - `--model <tag>` / `OLLAMA_WORKER_MODEL` — default single-worker model (disables auto-selection when set)
  - `--parallel-model <tag>` / `OLLAMA_WORKER_PARALLEL_MODEL` — recommended model for concurrent subagents
  - `--disable-thinking` / `OLLAMA_WORKER_DISABLE_THINKING` — set `1` to disable verbose reasoning by default
  - `--idle-timeout <S>` / `OLLAMA_WORKER_IDLE_TIMEOUT_SECONDS` — default idle watchdog timeout in seconds (alias: `--idle-timeout-seconds`)
  - `--sync-max-wall <S>` / `OLLAMA_WORKER_SYNC_MAX_WALL_SECONDS` — default wall-clock timeout in seconds for sync `delegate_coding_task` (alias: `--sync-max-wall-seconds`)
  - `--max-wall <S>` / `OLLAMA_WORKER_MAX_WALL_SECONDS` — default wall-clock timeout in seconds for async `start_coding_task` (alias: `--max-wall-seconds`)
  - `--tune-ollama` — apply recommended `OLLAMA_NUM_PARALLEL`, `OLLAMA_MAX_LOADED_MODELS`, `OLLAMA_CONTEXT_LENGTH`, `OLLAMA_KV_CACHE_TYPE`, and `OLLAMA_FLASH_ATTENTION` (`launchctl` on macOS; prints exports elsewhere)
- **Git-Ignored Local Experimentation Overrides:** Drop machine-local settings into `ollama-worker/.env.local` (dotenv `KEY=VALUE` lines) or `ollama-worker/worker.local.json` (JSON object) to experiment with models, context sizes, concurrency, thinking mode, or watchdog timeouts without dirtying git. Explicit process environment variables and `mcp_config.json` overrides always take precedence over local override files.
- **Built-in Warnings:**
  - **Non-unified no-GPU fallback:** On non-unified Linux or Windows hosts with no detected GPU VRAM, `hardware.py` emits a warning so system RAM is not mistaken for GPU VRAM.
  - **KV-cache & context pressure:** On `<= 16 GB` hosts (`compact-<=16gb`, which defaults to `max_parallel_workers=1` and `OLLAMA_CONTEXT_LENGTH=16384`), opting into `OLLAMA_NUM_PARALLEL=2` allocates `2x` KV cache — use a small fitting native tool-calling model (`<= 5 GB`, e.g., `qwen3:4b` or `gemma4:e4b`) and keep `OLLAMA_MAX_LOADED_MODELS=1` to avoid swap spill or model thrashing. Use `--context-length 32768` only when large context is needed.
  - **Raw-JSON & template-leak guard:** `provider.py` tracks live `Agent` step telemetry (`phase`, `thinking_chunks`, `tool_calls`, `turns`, `last_tool`), enforces idle/wall watchdogs (`idle_timeout_seconds`, `max_wall_seconds`, `disable_thinking`), force-aborts the underlying harness subprocess on cancel/timeout, and classifies unexecuted raw JSON tool calls (`"arguments"`/`"parameters"`, including fenced blocks) or leaked template tokens (`<channel|>`) with `0` executed tools as `status=tool_call_error`.
  - **Workspace collisions:** Running two concurrent `delegate_coding_task` calls in the same directory emits a collision warning; assign disjoint files or separate `git worktree` paths.

### Benchmarking & Tuning New Models

When testing a new machine or evaluating a newly pulled Ollama model:

1. **Inspect detected hardware, tier, and memory budget:**
   ```zsh
   python3 ollama-worker/hardware.py --json
   ```
2. **Run the live worker smoke test against a specific model tag:**
   ```zsh
   ./ollama-worker/.venv/bin/python ollama-worker/test_worker.py --model <tag>
   ```
3. **Verify GPU residency, quantization, and context allocation during a run:**
   ```zsh
   ollama ps
   ```
   Confirm `PROCESSOR` stays `100% GPU` (no unexpected `CPU/GPU` spill) and `CONTEXT` matches your configured `OLLAMA_CONTEXT_LENGTH`. Use `ollama-worker/.env.local` or `ollama-worker/worker.local.json` to iterate on `OLLAMA_WORKER_MODEL`, `OLLAMA_WORKER_DISABLE_THINKING`, and timeout settings cleanly.

### Using with Other MCP Clients (Codex CLI, Claude Code, Cursor, Claude Desktop)

Because `ollama-worker/server.py` speaks standard **STDIO JSON-RPC 2.0 MCP**, any MCP-capable client can mount it without any Antigravity IDE or account:

- **No Antigravity IDE/account required:** `google-antigravity` in `ollama-worker/.venv` is used strictly as the local `LocalOpenAIAgentConfig` runner talking to `http://localhost:11434/v1`—no Antigravity IDE, login, or cloud account is required when invoking `ollama-worker` from Codex, Claude Code, Cursor, or Desktop apps.
- **Quick generator:** Run `./install_plugin.sh --print-client-configs` from the repo root to print all snippets below with your exact `$REPO_ROOT` paths resolved without modifying `~/.gemini/config/plugins/`.

#### Codex CLI / ChatGPT Desktop Codex (Work) Mode

Add the server with `codex mcp add`:
```zsh
codex mcp add ollama-worker -- /abs/path/to/antigravity-ollama-worker/ollama-worker/.venv/bin/python /abs/path/to/antigravity-ollama-worker/ollama-worker/server.py
```
Or add `[mcp_servers.ollama-worker]` directly to `~/.codex/config.toml`:
```toml
[mcp_servers.ollama-worker]
command = "/abs/path/to/antigravity-ollama-worker/ollama-worker/.venv/bin/python"
args = ["/abs/path/to/antigravity-ollama-worker/ollama-worker/server.py"]
```
- Codex reads `.agents/skills/radical-spec-delegate/SKILL.md` directly via the standard `.agents/skills/` layout.
- *Note:* Standard ChatGPT chat mode connects to remote HTTPS/SSE MCP servers rather than local STDIO subprocesses; use Codex CLI or ChatGPT Desktop Codex (Work) mode for local STDIO `ollama-worker`.

#### Claude Code

Add the server via CLI:
```zsh
claude mcp add ollama-worker -- /abs/path/to/antigravity-ollama-worker/ollama-worker/.venv/bin/python /abs/path/to/antigravity-ollama-worker/ollama-worker/server.py
```
Or configure `.mcp.json` (project) / `~/.claude.json` (user) with `"type": "stdio"`:
```json
{
  "mcpServers": {
    "ollama-worker": {
      "type": "stdio",
      "command": "/abs/path/to/antigravity-ollama-worker/ollama-worker/.venv/bin/python",
      "args": [
        "/abs/path/to/antigravity-ollama-worker/ollama-worker/server.py"
      ]
    }
  }
}
```
- To apply the delegation workflow in Claude Code, reference `@.agents/skills/radical-spec-delegate/SKILL.md` and `@.agents/rules/quota-delegation.md` from your project's `CLAUDE.md` (or link/copy them into `.claude/skills/`).

#### Cursor / Claude Desktop

Add `mcpServers` to `~/.cursor/mcp.json` (or project `.cursor/mcp.json`) for Cursor, or `claude_desktop_config.json` for Claude Desktop:
```json
{
  "mcpServers": {
    "ollama-worker": {
      "command": "/abs/path/to/antigravity-ollama-worker/ollama-worker/.venv/bin/python",
      "args": [
        "/abs/path/to/antigravity-ollama-worker/ollama-worker/server.py"
      ]
    }
  }
}
```
- **GUI app environment note:** GUI desktop apps (Cursor, Claude Desktop, ChatGPT Desktop) do **not** inherit shell exports from `~/.zshrc` or `~/.bashrc`. Configure overrides using git-ignored `ollama-worker/.env.local` / `ollama-worker/worker.local.json`, or add an `"env": { ... }` object inside the client's MCP JSON config.

When calling `delegate_coding_task` or `start_coding_task` from any client:
- Pass an **absolute** `workspace_path` and a self-contained **Radical Spec** (objective, file scope, invariants, ordered steps, and verification command).
- `policies.py` enforces the `run_command` safety guard locally regardless of which MCP client initiated the request.

See [CHECKLIST.md](CHECKLIST.md) for host tier tables, Ollama memory/context tuning, verification steps, and troubleshooting.

---

*Co-authored with Google Antigravity.*
