# Ollama Worker Setup & Verification Checklist

## Prerequisites & Environment

- **OS:** macOS, Linux, or Windows
- **Python:** `>=3.10`
- **Virtual Environment:** `<REPO_ROOT>/ollama-worker/.venv` (`google-antigravity`, plus optional `mcp-harness` + `pyyaml`)
- **Ollama:** Installed and reachable at `http://localhost:11434/api/tags` with at least one tool-capable local model

---

## 1. Dynamic Host Scaling, Overrides & Ollama Daemon Tuning

`ollama-worker/hardware.py` profiles the host OS (macOS, Linux, Windows), CPU performance cores, and unified memory or summed multi-GPU `nvidia-smi` VRAM at startup and computes a `WorkerScalingProfile` (`compact-<=16gb`, `mid-24gb-36gb`, `high-48gb`, `high-64gb`, or `ultra-96gb+`), enforcing concurrency across STDIO subagent processes via `WorkerSlotGate` (`fcntl.flock` slot locks).

| Host Tier | `OLLAMA_NUM_PARALLEL` | `OLLAMA_MAX_LOADED_MODELS` | `OLLAMA_CONTEXT_LENGTH` | Recommended Single Model *(fallback if auto-select finds none)* | Recommended Parallel Model |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `compact-<=16gb` *(<= 18 GB)* | `1` *(safe default)* | `1` | `16384` *(opt into `32768` via `--context-length 32768`)* | `gemma4-32k:latest` | `qwen3:4b` *(opt-in via `--max-parallel 2`)* |
| `mid-24gb-36gb` *(> 18–44 GB)* | `2` *(if >=2 cores)* | `1` (<30 GB) / `2` | `32768` | `gemma4-32k:latest` | `gemma4-32k:latest` |
| `high-48gb` *(44–60 GB)* | `2–4` *(min(4, cores//2))* | `2` | `65536` | `gemma4-32k:latest` | `gemma4-32k:latest` |
| `high-64gb` *(60–90 GB)* | `2–6` *(min(6, cores//2))* | `2` | `98304` | `gemma4-32k:latest` | `gemma4-32k:latest` |
| `ultra-96gb+` *(>= 90 GB)* | `2–8` *(min(8, cores//2))* | `3` | `131072` | `gemma4-32k:latest` | `gemma4-32k:latest` |

### Customization Knobs (`install_plugin.sh` Flags, Environment Variables & Local Overrides)

You can inspect your machine's detected profile anytime with `python3 ollama-worker/hardware.py --json` (or via the `get_worker_scaling_profile` MCP tool), and override any dimension via `install_plugin.sh` flags, `OLLAMA_WORKER_*` environment variables, or git-ignored local experimentation files (`ollama-worker/.env.local` or `ollama-worker/worker.local.json`):

| Environment Variable | `install_plugin.sh` Flag | Effect |
| :--- | :--- | :--- |
| `OLLAMA_WORKER_MAX_PARALLEL` | `--max-parallel <N>` | Explicit max concurrent worker slots (`>= 1`; overrides auto/core cap) |
| `OLLAMA_WORKER_MAX_CORES` | `--max-cores <N>` | Overrides effective CPU cores and caps auto-computed parallelism |
| `OLLAMA_WORKER_MEMORY_GB` | `--memory-gb <GB>` | Overrides detected RAM/VRAM (useful in VMs/containers) |
| `OLLAMA_WORKER_CONTEXT_LENGTH` | `--context-length <N>` | Overrides recommended `OLLAMA_CONTEXT_LENGTH` (`>= 4096`) |
| `OLLAMA_WORKER_MODEL` | `--model <tag>` | Explicit default single-worker model tag (disables auto-selection when set) |
| `OLLAMA_WORKER_PARALLEL_MODEL` | `--parallel-model <tag>` | Recommended model tag when running parallel subagents |
| `OLLAMA_WORKER_DISABLE_THINKING` | `--disable-thinking` | Sets `1` to disable verbose reasoning by default |
| `OLLAMA_WORKER_IDLE_TIMEOUT_SECONDS` | `--idle-timeout <S>` *(alias: `--idle-timeout-seconds`)* | Default idle watchdog timeout in seconds before aborting stalled turns |
| `OLLAMA_WORKER_SYNC_MAX_WALL_SECONDS` | `--sync-max-wall <S>` *(alias: `--sync-max-wall-seconds`)* | Default wall-clock timeout in seconds for sync `delegate_coding_task` |
| `OLLAMA_WORKER_MAX_WALL_SECONDS` | `--max-wall <S>` *(alias: `--max-wall-seconds`)* | Default wall-clock timeout in seconds for async `start_coding_task` |
| `OLLAMA_WORKER_LOCK_DIR` | *(env / local file only)* | Custom directory for cross-process `slot-*.lock` files |
| `OLLAMA_WORKER_DISABLE_SLOT_LOCK` | *(env / local file only)* | Set `1` to disable `fcntl.flock` and use per-process `asyncio.Semaphore` |

- **Git-ignored local experimentation overrides:** Create `ollama-worker/.env.local` (dotenv `KEY=VALUE`) or `ollama-worker/worker.local.json` (JSON object) to test models, context lengths, thinking flags, or watchdog timeouts per host without dirtying git. Explicit environment variables and `mcp_config.json` overrides always take precedence over local override files.

### Important Scaling Warnings

- **Non-unified Linux/Windows no-GPU warning:** If no dedicated GPU VRAM is detected on a non-unified host, `hardware.py` emits a warning and falls back to system RAM so CPU-only RAM is not mistaken for GPU VRAM.
- **16 GB default is `max_parallel_workers=1`, `OLLAMA_CONTEXT_LENGTH=16384`:** `16384` context keeps KV-cache pressure low on 16 GB hosts (`--context-length 32768` is opt-in). `provider.py` tracks live step telemetry (`phase`, `idle`, `thinking_chunks`, `tool_calls`, `turns`, `last_tool`), enforces idle/wall watchdogs (`idle_timeout_seconds`, `max_wall_seconds`, `disable_thinking`), force-terminates child harness processes on cancel/shutdown, and flags unexecuted raw JSON tool payloads (`"arguments"`/`"parameters"`) or leaked template tokens (`<channel|>`) as `status=tool_call_error`.
- **KV cache multiplies with `OLLAMA_NUM_PARALLEL`:** Opting into `OLLAMA_NUM_PARALLEL=2` allocates `2x` KV cache upfront. On `<= 16 GB` machines, use a small fitting native tool-calling model (`<= 5 GB`, e.g., `qwen3:4b` or `gemma4:e4b` via `--parallel-model`) for 2 concurrent subagents; running 2 slots of a `9 GB+` model risks CPU/swap spill.
- **Avoid model thrashing (`OLLAMA_MAX_LOADED_MODELS=1`):** On `<= 16 GB` hosts, keep concurrent subagents on the same model tag. Requesting two different models concurrently forces Ollama to evict and reload weights from disk.
- **Daemon defaults to `OLLAMA_NUM_PARALLEL=1`:** Unless tuned and restarted, Ollama queues concurrent requests serially even when `WorkerSlotGate` allows multiple slots.
- **Workspace write collisions:** Running parallel workers on the same `workspace_path` triggers a collision warning; give each subagent disjoint files or separate `git worktree` paths.

### Applying Daemon Tuning

- [ ] **Recommended (dynamic per host):** Preview or apply host-tuned daemon variables with `install_plugin.sh`:
  ```zsh
  # Dry-run (prints host profile + recommended launchctl/export commands):
  ./install_plugin.sh

  # Opt-in 2-slot parallel subagent tuning on a compact macOS host (using a <=5 GB native tool-calling model):
  ./install_plugin.sh --max-parallel 2 --parallel-model qwen3:4b --tune-ollama
  ```
- [ ] *(Manual macOS `launchctl` example for a 2-slot host)*:
  ```zsh
  launchctl setenv OLLAMA_NUM_PARALLEL 2
  launchctl setenv OLLAMA_MAX_LOADED_MODELS 1
  launchctl setenv OLLAMA_CONTEXT_LENGTH 32768
  launchctl setenv OLLAMA_KV_CACHE_TYPE q8_0
  launchctl setenv OLLAMA_FLASH_ATTENTION 1
  ```
- [ ] *(Optional, if launching `ollama serve` manually from Terminal)* Add equivalent exports to `~/.zshrc` or `~/.bashrc`.
- [ ] Fully quit and restart Ollama so the new environment variables take effect:
  ```zsh
  pkill -x Ollama || true
  pkill -x ollama || true
  open -a Ollama
  ```
- [ ] Load a coding model briefly and verify `CONTEXT` and `100% GPU` via `ollama ps`:
  ```zsh
  ollama run <your-fitting-model-tag> "Reply with OK"
  ollama ps
  ```

---

## 2. Tool-Capable Model Selection

When `model=""` and `OLLAMA_WORKER_MODEL` is unset, `ollama-worker/provider.py` queries `/api/tags` and `/api/show` and automatically selects the largest installed `tools`-capable model whose size fits within `effective_memory_gb` (leaving ~28% KV-cache headroom). `list_local_ollama_models` marks every installed model as `[fits]` or `[may spill to CPU]`.

- [ ] Pull one or more `tools`-capable coding models sized for your machine's `effective_memory_gb`:
  ```zsh
  ollama pull gemma4:latest
  ollama pull qwen3:8b
  ```
- [ ] *(Optional example custom `Modelfile`)* [`examples/gemma4-32k/Modelfile`](examples/gemma4-32k/Modelfile) is included principally as an example implementation for building a 32K-context custom model—not as a mandatory default:
  ```zsh
  ollama create gemma4-32k -f examples/gemma4-32k/Modelfile
  ```
- [ ] Avoid delegating to models flagged `[may spill to CPU]` (which cause slow CPU/GPU split offloading) or non-tool / embedding models (e.g., `gemma2:9b`, `nomic-embed-text`, `bge-m3`, `all-minilm`).

---

## 3. Installing as a Global Antigravity Plugin (Recommended)

Use [install_plugin.sh](install_plugin.sh) so `.agents/` and `plugin/` stay the single source of truth in Git while generating concrete local paths in `~/.gemini/config/plugins/ollama-worker/`:

- [ ] Run the idempotent plugin installer from the repository root:
  ```zsh
  ./install_plugin.sh
  ```
  This syncs `plugin/plugin.json`, `.agents/skills/radical-spec-delegate/SKILL.md`, `rules/AGENTS.md` (frontmatter stripped from `.agents/rules/quota-delegation.md`), and generates `mcp_config.json` from [mcp_config.snippet.json](ollama-worker/mcp_config.snippet.json).
- [ ] In Antigravity IDE/App, open **Customizations** (or **MCP Servers** > **Refresh**; in `agy` CLI run `/mcp`) and confirm `ollama-worker` is enabled and exposes `list_local_ollama_models`, `delegate_coding_task`, resource `ollama://models`, and prompt `radical_spec`.

### Alternative: Other MCP Clients (Codex CLI, Claude Code, Cursor, Claude Desktop) & Standalone `mcp-harness`

No Antigravity IDE or account is required (`google-antigravity` in `ollama-worker/.venv` only provides the local `LocalOpenAIAgentConfig` runner talking to `http://localhost:11434/v1`). Print all resolved snippets for your repo path anytime with:
```zsh
./install_plugin.sh --print-client-configs
```

- [ ] **Codex CLI / ChatGPT Desktop Codex (Work) mode:**
  ```zsh
  codex mcp add ollama-worker -- "$PWD/ollama-worker/.venv/bin/python" "$PWD/ollama-worker/server.py"
  ```
  Or add `[mcp_servers.ollama-worker]` to `~/.codex/config.toml` (`command` + `args` pointing to `ollama-worker/.venv/bin/python` and `ollama-worker/server.py`). Codex reads `.agents/skills/` natively; standard ChatGPT chat mode requires an HTTPS/SSE bridge rather than local STDIO.
- [ ] **Claude Code:**
  ```zsh
  claude mcp add ollama-worker -- "$PWD/ollama-worker/.venv/bin/python" "$PWD/ollama-worker/server.py"
  ```
  Or add `"type": "stdio"` inside `.mcp.json` / `~/.claude.json`, and reference `@.agents/skills/radical-spec-delegate/SKILL.md` and `@.agents/rules/quota-delegation.md` from `CLAUDE.md` (or link into `.claude/skills/`).
- [ ] **Cursor / Claude Desktop / Standalone `mcp_config.json`:**
  Preview resolved JSON with `sed "s|/path/to/antigravity-ollama-worker|$PWD|g" ollama-worker/mcp_config.snippet.json` and merge into `~/.cursor/mcp.json` / `.cursor/mcp.json` (Cursor), `claude_desktop_config.json` (Claude Desktop), `~/.gemini/config/mcp_config.json`, or `.agents/mcp_config.json`. Because GUI desktop apps do not inherit `~/.zshrc` or `~/.bashrc` exports, place overrides in git-ignored `ollama-worker/.env.local` / `worker.local.json` or inside the MCP JSON `"env"` block.
- [ ] *(Optional — if you bring your own `mcp-harness` package)* Launch `OllamaWorkerProvider` directly via [harness.yml](ollama-worker/harness.yml):
  ```zsh
  PYTHONPATH="$PWD/ollama-worker" \
  "$PWD/ollama-worker/.venv/bin/python" \
  -m mcp_harness -c "$PWD/ollama-worker/harness.yml"
  ```

---

## 4. Verification Tests

- [ ] **Offline Protocol, Fallback & Policy Check:**
  ```zsh
  ./ollama-worker/.venv/bin/python ./ollama-worker/test_worker.py --offline-only
  ```
- [ ] **Full Smoke Test (`test_worker.py`):**
  Run the standalone smoke test against your local Ollama instance:
  ```zsh
  ./ollama-worker/.venv/bin/python ./ollama-worker/test_worker.py
  ```
- [ ] **MCP Tool Discovery in Your Client:**
  In a new chat (Antigravity, Codex CLI, Claude Code, Cursor, or Claude Desktop), ask:
  > "Call `list_local_ollama_models` from `ollama-worker` and show me the installed models."
- [ ] **Real Delegated Coding Task:**
  Ask your MCP client to implement a small multi-file feature or unit test in a git-tracked workspace using `radical-spec-delegate`, then verify:
  1. `ollama ps` shows the active coding model (`100% GPU` and your configured `CONTEXT`).
  2. `git diff` in the target workspace shows the expected clean local edits.

---

## 5. Benchmarking & Tuning New Models

Use this workflow whenever bringing up a new host or evaluating a newly pulled Ollama model:

- [ ] **Check host hardware, scaling tier, and memory budget:**
  ```zsh
  python3 ollama-worker/hardware.py --json
  ```
- [ ] **Run the worker smoke test against a candidate model tag:**
  ```zsh
  ./ollama-worker/.venv/bin/python ollama-worker/test_worker.py --model <tag>
  ```
- [ ] **Verify GPU residency and context window while a task runs:**
  ```zsh
  ollama ps
  ```
  Confirm `PROCESSOR` reports `100% GPU` (no unexpected `CPU/GPU` spill) and `CONTEXT` matches your configured `OLLAMA_CONTEXT_LENGTH`. Iterate on `OLLAMA_WORKER_MODEL`, `OLLAMA_WORKER_DISABLE_THINKING`, `OLLAMA_WORKER_IDLE_TIMEOUT_SECONDS`, `OLLAMA_WORKER_SYNC_MAX_WALL_SECONDS`, and `OLLAMA_WORKER_MAX_WALL_SECONDS` inside git-ignored `ollama-worker/.env.local` or `ollama-worker/worker.local.json`.

---

## 6. Troubleshooting Quick Checks

- **Config drift after editing `.agents/skills/` or `.agents/rules/`:**
  Re-run `./install_plugin.sh` so `~/.gemini/config/plugins/ollama-worker/` picks up the latest repo changes.
- **Stdio JSON framing errors / MCP disconnect on startup:**
  Ensure nothing prints to `stdout` in `server.py`. Confirm `logging.basicConfig(stream=sys.stderr, level=logging.WARNING, force=True)` stays at the very top of `ollama-worker/server.py` before any `google.antigravity`, `mcp`, or `mcp_harness` imports.
- **Model forgets instructions or truncates tool calls:**
  Run `ollama ps` during a task and check `CONTEXT`. If it shows `4096` or `8192` instead of your configured `OLLAMA_CONTEXT_LENGTH`, daemon env settings were not picked up—fully quit Ollama (`pkill -x Ollama` on macOS) and relaunch it.
- **Slow generation / CPU-GPU offload split (`CPU/GPU` split in `ollama ps`):**
  The loaded model + KV cache exceeds available VRAM. Switch to a smaller `[fits]` model, or lower `OLLAMA_CONTEXT_LENGTH` (e.g., `16384`).
- **Stale `.venv` or wrong Python path:**
  Verify `./ollama-worker/.venv/bin/python --version` works and matches the `"command"` path in your generated `mcp_config.json`.
