"""Startup diagnostics for Dynamic Reflexive Memory external dependencies.

Updates:
    v0.1 - 2025-11-06 - Added runtime checks for Redis, ChromaDB, litellm, and
        credential prerequisites with informative warnings.
    v0.2 - 2025-11-07 - Treated configured Azure embedding deployments as valid.
    v0.3 - 2026-08-05 - Simplified LiteLLM package availability typing.
    v0.4 - 2026-08-05 - Derived the expected LiteLLM version from installed
        package dependency metadata instead of a stale local literal.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from importlib import metadata
from pathlib import Path
from typing import Any, List, Optional, cast

from config.settings import AppConfig, EmbeddingConfig
from core.exceptions import HealthCheckError
from core.sqlite_memory import SQLiteMemoryCollection

LOGGER = logging.getLogger("drm.health")
PACKAGE_NAME = "dynamic-reflexive-memory"


def run_startup_checks(config: AppConfig) -> List[str]:
    """Validate external dependencies; return warnings when falling back."""

    warnings: List[str] = []
    warnings.extend(_check_redis(config))
    warnings.extend(_check_long_term_memory(config))
    warnings.extend(_check_litellm())
    warnings.extend(_check_credentials(config))
    return warnings


def _check_redis(config: AppConfig) -> List[str]:
    try:
        import redis as redis_module
    except ImportError:
        return [
            "redis client not installed; using in-memory working memory fallback.",
        ]

    redis_cfg = config.memory.redis
    client = cast(Any, redis_module).Redis(
        host=redis_cfg.host,
        port=redis_cfg.port,
        db=redis_cfg.db,
        socket_timeout=1,
    )
    try:
        client.ping()
    except Exception as exc:  # pragma: no cover - runtime dependent
        LOGGER.warning(
            "Redis connectivity check failed (%s); using in-memory fallback.", exc
        )
        return [
            "redis unavailable; using in-memory working memory fallback.",
        ]
    return []


def _check_long_term_memory(config: AppConfig) -> List[str]:
    storage_cfg = config.memory.chromadb
    try:
        SQLiteMemoryCollection(
            Path(storage_cfg.persist_directory), storage_cfg.collection
        )
    except (OSError, sqlite3.Error) as exc:
        LOGGER.warning(
            "SQLite memory availability check failed (error_type=%s).",
            type(exc).__name__,
        )
        return ["SQLite long-term memory unavailable; using in-memory fallback."]
    return []


def _check_litellm() -> List[str]:
    try:
        installed = metadata.version("litellm")
    except metadata.PackageNotFoundError:
        raise HealthCheckError(
            "litellm is required for workflow execution but is missing."
        )

    expected = _expected_litellm_version()
    if expected is None:
        return [
            "litellm dependency specification unavailable; cannot verify installed version."
        ]
    if installed != expected:
        return [f"litellm version {installed} detected; expected {expected}."]
    return []


def _expected_litellm_version() -> Optional[str]:
    """Read the exact LiteLLM pin from installed DRM package metadata."""
    try:
        requirements = metadata.requires(PACKAGE_NAME) or []
    except metadata.PackageNotFoundError:
        return None

    for requirement in requirements:
        name, separator, version = requirement.partition("==")
        if name.strip().lower() != "litellm" or not separator:
            continue
        expected = version.partition(";")[0].strip()
        if expected:
            return expected
    return None


def _check_credentials(config: AppConfig) -> List[str]:
    warnings: List[str] = []
    azure_workflows = [
        name
        for name, workflow in config.llm.workflows.items()
        if workflow.provider.lower() == "azure"
    ]
    if azure_workflows:
        missing = [
            var
            for var in ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT")
            if not os.getenv(var)
        ]
        if missing:
            warnings.append("Azure OpenAI credentials missing: " + ", ".join(missing))

    embedding = config.embedding
    if embedding and embedding.provider.lower() == "azure":
        if not _is_azure_embedding_configured(embedding):
            warnings.append(
                "Azure embedding deployment not set; defaulting to model identifier."
            )

    return warnings


_OPENAI_STANDARD_EMBEDDING_MODELS = {
    "text-embedding-3-large",
    "text-embedding-3-small",
}


def _is_azure_embedding_configured(embedding: EmbeddingConfig) -> bool:
    """Return True when an Azure embedding deployment name is configured."""
    if os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"):
        return True

    model_name = embedding.model.strip()
    if not model_name:
        return False

    return model_name.lower() not in _OPENAI_STANDARD_EMBEDDING_MODELS
