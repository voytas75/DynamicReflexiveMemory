# Dynamic Reflexive Memory

Dynamic Reflexive Memory (DRM) is an adaptive memory substrate for LLM workflows that unifies short-term Redis state, long-term SQLite memory with vector search, and reflective review cycles to maintain continuity between reasoning sessions.

## Installation

```bash
uv sync --frozen
# alternatywnie bez uv: python -m venv .venv && pip install -e .
docker compose up -d
```

## Quick Start

```bash
# Set environment variables
export AZURE_OPENAI_API_KEY="your-key"
export AZURE_OPENAI_ENDPOINT="https://your-endpoint.openai.azure.com"
export AZURE_OPENAI_EMBEDDING_DEPLOYMENT="text-embedding-3-large"
export OLLAMA_BASE_URL="http://localhost:11434"

# Launch DRM (GUI or CLI)
uv run python main.py --mode gui
uv run python main.py --mode cli --task "Draft integration plan"

# Print raw task output only in a trusted terminal
uv run python main.py --mode cli --task "Draft integration plan" --show-result
```

## Features

- Local-first Python runtime with optional PySide6 GUI dashboard.
- Configurable LiteLLM routing across fast, reasoning, and local workflows.
- Unified memory manager spanning Redis working memory and SQLite episodic/semantic stores with reflective review cycles.
- Drift analytics, telemetry panels, and self-adjustment heuristics that surface controller health and automate mitigation plans.
- CI-aligned quality gates for Ruff and strict Pyright; pytest remains available for local regression checks.
- CLI workflows return non-zero status on execution failures; raw task output requires `--show-result`.

## Developer

- Read the full developer guide in [README-DEV.md](README-DEV.md) for environment details, .env guidance, and deep-dive documentation.
- Track release history in [CHANGELOG.md](CHANGELOG.md).

## License

Released under the [MIT License](LICENSE).
