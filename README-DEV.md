# Dynamic Reflexive Memory – Developer Guide

## Current Status
- Primary entry point is `main.py`, which launches the PySide6 GUI by default and falls back to CLI mode automatically in headless environments.
- Data layer combines Redis (working memory), SQLite (episodic/semantic stores), and persisted review cycles handed off to the GUI telemetry panels.
- Strict typing enforced through Pydantic models, dataclasses, and Pyright strict mode for core modules.
- Local runtime first; external providers are optional and configured through environment variables or `config/config.json`.
- `uv` is supported for environment creation, installs, and command execution; plain `pip`/`venv` remains valid.

## Versioning
- The package-release source of truth is `[project].version` in `pyproject.toml` (currently `0.1.0`).
- The `version` key in `config/config.example.json` is preserved configuration-document data; it is not a package-release version.
- Changelog entries `0.1.1`–`0.1.9` are historical development milestones, not tagged or GitHub-released packages. Create a deliberate version bump and Git tag together for the next release.

## Environment & Tooling
- Target interpreter: **Python 3.12**; create a dedicated virtual environment per workspace.
- Linting and formatting: Ruff (`ruff check` and `ruff format`).
- Type checking: `pyright` in strict mode before publishing changes.
- Testing stack: `pytest`, `pytest-asyncio`, `pytest-cov`, `hypothesis`, and `vcrpy` for HTTP fixtures.

## Detailed Getting Started
1. **Create the synchronized developer environment**
   ```bash
   uv sync --all-extras --frozen
   ```
   Fallback without `uv`:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"
   ```
2. **Launch local services**
   ```bash
   docker compose up -d
   ```
   - Redis listens on port `6379`.
   - SQLite stores long-term memory in `drm_memory.sqlite3` under the configured `memory.chromadb.persist_directory`.
     On first use of a collection, DRM imports its live records from the ChromaDB 0.5 database `chroma.sqlite3` in that directory.
     Stop any previous DRM process before upgrading. The original database and index files are kept as a backup. New writes go to SQLite.
     With Azure embeddings configured, the first vector search for each layer regenerates and caches missing vectors from the imported documents. Vector search ranks the records in the requested layer by squared Euclidean distance.
     When embeddings are unavailable, SQLite still persists records and supports text search.
   - Ollama (port `11434`) can serve local models; pull models with `ollama pull <model>`.
3. **Run DRM**
   ```bash
   # GUI
   uv run python main.py --mode gui

   # CLI/task runner
   uv run python main.py --mode cli --task "Draft integration plan" --feedback "Looks good"

   # Explicit raw output for a trusted local terminal only
   uv run python main.py --mode cli --task "Draft integration plan" --show-result
   ```
   CLI workflow failures return a non-zero exit code. A completed task with incomplete persistence returns exit code `2`, logs only the affected storage boundaries, and should be retried after storage remediation; automatic drift mitigation is skipped when a primary persistence boundary fails. `long_term_memory:volatile` specifically means the SQLite store accepted only process-local fallback data, so long-term memory will not survive a restart until durable SQLite storage is restored. Default console logs redact prompts, results, feedback, and provider failures: execution/review and Azure embedding/SQLite storage failures expose only the stage or layer, attempt where applicable, and exception-class label. `--show-result` is an explicit opt-in that writes raw task output to stdout.

## Configuration & Secrets
- Copy `config/config.example.json` to `config/config.json` and update provider credentials before first run.
- `config/config.json` holds workflow routing, model identifiers, and storage paths; task execution and automated review share Azure/Ollama LiteLLM routing, including `OLLAMA_BASE_URL` override and WSL2 host detection.
- `config/logging.conf` defines structured log routing (telemetry, spans, metrics). Extend handlers here instead of in code.
- Environment variables load through `.env` (managed by `python-dotenv`). Never commit `.env` files.
- Missing or invalid credentials raise descriptive `WorkflowError` exceptions with contextual hints; propagate new errors through custom exception types.

## Environment Variables (.env)
| Variable | Purpose |
| --- | --- |
| `AZURE_OPENAI_API_KEY` | Required for Azure-hosted LLM calls via LiteLLM. |
| `AZURE_OPENAI_ENDPOINT` | Base endpoint for Azure OpenAI deployments. |
| `AZURE_OPENAI_API_VERSION` | Optional version override for Azure OpenAI REST API. |
| `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` | Overrides the default `text-embedding-3-large` embedding deployment. |
| `OLLAMA_BASE_URL` | Points DRM to a remote/local Ollama instance (auto-detected on WSL2, but overridable). |
| `DRM_MEMORY_LOG_PATH` | Repoints the memory revision log from `data/logs/memory_revisions.jsonl`. |
| `DRM_MEMORY_AUDIT_LOG_MODE` | Defaults to `redacted`; set explicitly to `full` only when raw revision payloads and replay are required in a trusted local environment. |

## Testing & Quality Gates
- Install dev requirements and run the full gate before merging:
  ```bash
  uv run --all-extras --frozen ruff check .
  uv run --all-extras --frozen ruff format --check .
  uv run --all-extras --frozen pyright
  ```
- Pytest remains a local regression tool and is not a required CI gate:
  ```bash
  uv run --all-extras --frozen pytest --cov --cov-fail-under=85 --disable-warnings -q
  ```
- Without `uv`, run the same commands directly from the activated virtualenv.
- Favor `hypothesis` strategies for boundary inputs (long prompts, Unicode edge cases, malformed JSON payloads).
- Redis acceptance provisions a temporary Docker container on a dynamically assigned loopback port; SQLite cutover tests use a temporary persistence directory and a deterministic local embedding function, so neither test requires a provider or project data.
- Mock outbound HTTP/database calls with `pytest-mock`, `vcrpy`, or async test clients to keep suites deterministic.
- Keep coverage ≥85% on core logic modules; justify exceptions in PR descriptions if temporary.

## Memory & Telemetry
- **Memory Revision Log**: mutations append redacted audit records to `data/logs/memory_revisions.jsonl`; use `DRM_MEMORY_LOG_PATH` to override for CI. Each application initialization atomically prunes records older than 30 days, discards malformed entries, and re-chains the retained log. Set `DRM_MEMORY_AUDIT_LOG_MODE=full` only for a trusted local audit session that explicitly requires raw payload replay.
- **Semantic Graph**: embeddings and relationship weights live in SQLite. Drift mitigation routines decay weights to prioritize fresh context.
- **Drift Analytics**: every controller run records latency, verdicts, mitigation plans, and SLO breaches. Access programmatically via `MemoryManager.list_drift_analytics()` or inspect in the GUI Drift Trends tab.
- **Prompt trust boundary**: retrieved working, episodic, semantic, relation, and review records are rendered as untrusted reference data and bounded to 6,000 characters; the current task instruction remains separate.
- **Observability**: extend `drm.metrics` and `drm.span` loggers for custom sinks. CLI logs retain execution metadata but omit prompts, results, feedback, and review text by default. Wrap external I/O with timeout-aware calls and surface actionable exception messages.

## CI & Automation
- GitHub Actions workflow `.github/workflows/ci.yml` runs `uv sync --all-extras --frozen` and then Ruff plus strict Pyright on each push/PR.
- `.github/workflows/codeql.yml` analyzes Python on pushes and pull requests; it is initially observational rather than a required merge check.
- Runtime dependencies are pinned in both `pyproject.toml` and `requirements.txt`; audit transitive dependencies regularly.
- Local CI-like verification can be run through `uv run --all-extras --frozen` after a frozen sync.

## Utilities
- **Memory Seeding**: run `python scripts/seed_memory.py` to populate demo working/episodic/semantic/review entries for GUI demos.
- **Manual Drift Review**: leverage the GUI "Memory Snapshot" and telemetry tabs to inspect the last five revisions and drift advisories.

## GUI Overview
- Workflow selector + task input wires into LiveTaskLoop executions without leaving the GUI.
- Background threads keep the UI responsive; status widgets stream live updates. A `partial` persistence outcome identifies only failed storage boundaries and instructs the operator to remediate storage and retry.
- Panels expose working/episodic/semantic/review slices, drift advisories, telemetry charts, and review history.
- Qt availability is guarded by an in-process display check plus a subprocess probe; the local regression suite verifies real `QT_QPA_PLATFORM=offscreen` initialisation and the no-PySide fallback without requiring `pytest-qt`.
- Settings editor inside the GUI allows on-the-fly config adjustments that persist across sessions (window size, workflow preference, etc.).

## Explicitly Deferred — Outside the Current Local-First Baseline

The following ideas are not active implementation work. Each requires a separate approved scope decision before code, dependencies, networking, or provider calls change:

1. Provider-backed acceptance using redacted, case-specific evidence.
2. WebSocket telemetry exposure or any external dashboard/listener.
3. CLI/webhook exports for drift analytics or any public/API deployment surface.
