"""Hybrid memory manager combining Redis and SQLite layers.

Updates:
    v0.1 - 2025-11-06 - Implemented Redis/ChromaDB memory scaffolding with graceful fallbacks for development environments.
    v0.2 - 2025-11-07 - Normalised timestamps to timezone-aware UTC handling.
    v0.3 - 2025-11-07 - Added revision logging and history export for memory operations.
    v0.4 - 2025-11-07 - Added semantic graph utilities and relation management APIs.
    v0.5 - 2025-11-07 - Instrumented memory operations with telemetry spans and metrics.
    v0.6 - 2025-11-07 - Added retrieval helpers, tamper-evident revision hashing, and replay utilities.
    v0.7 - 2025-11-08 - Added resilient Redis reconnection and fallback handling.
    v0.8 - 2025-11-08 - Published telemetry metrics snapshots for GUI monitoring.
    v0.9 - 2025-11-08 - Added drift analytics layer and metrics reporting hooks.
    v0.10 - 2026-05-11 - Tightened metric payload typing and JSON score/latency coercion for strict mypy.
    v0.11 - 2026-08-05 - Added atomic 30-day retention for revision logs.
    v0.12 - 2026-08-05 - Added strict Pyright-safe Chroma response and payload narrowing.
    v0.13 - 2026-08-05 - Preserved Redis fallback TTL and outage writes across reconnect.
    v0.14 - 2026-08-05 - Extracted revision logging into core.memory_revisions.
    v0.15 - 2026-08-05 - Exposed durable long-term storage state so callers cannot
        report process-local Chroma fallback as a complete persistence success.
    v0.16 - 2026-08-05 - Redacted Azure embedding and Chroma storage failure
        details from default logs and domain errors.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from math import ceil, isfinite
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, cast

from config.settings import AppConfig, EmbeddingConfig
from core.exceptions import MemoryError
from core.memory_revisions import MemoryRevisionLogger
from core.sqlite_memory import SQLiteMemoryCollection
from core.telemetry import emit_metric, log_span, publish_event
from models.memory import (
    DriftAnalyticsRecord,
    EpisodicMemoryEntry,
    ReviewRecord,
    SemanticNode,
    WorkingMemoryItem,
)

redis_module: Any

try:  # pragma: no cover - optional dependency
    import redis as redis_module
except ImportError:  # pragma: no cover - handled gracefully
    redis_module = None

try:  # pragma: no cover - optional dependency
    from openai import AzureOpenAI as _AzureOpenAI
except ImportError:  # pragma: no cover
    AzureOpenAI = cast(Any, None)
else:
    AzureOpenAI = cast(Any, _AzureOpenAI)

LOGGER = logging.getLogger("drm.memory")

SEMANTIC_NODE_PREFIX = "node:"
MAX_WORKING_MEMORY_ITEMS = 100
SEMANTIC_RELATION_DECAY = 0.85
SEMANTIC_RELATION_MIN_THRESHOLD = 0.05


class RedisMemoryStore:
    """Adapter around Redis for working memory operations."""

    def __init__(self, config: AppConfig) -> None:
        redis_cfg = config.memory.redis
        self._host = redis_cfg.host
        self._port = redis_cfg.port
        self._db = redis_cfg.db
        self._ttl_seconds = redis_cfg.ttl_seconds
        self._client: Optional[Any] = None
        self._fallback: Dict[str, WorkingMemoryItem] = {}
        self._logger = logging.getLogger("drm.memory.redis")

        if redis_module is None:
            self._logger.warning(
                "Redis python client unavailable; using in-memory fallback store."
            )
            return

        self._initialise_client()

    def put(self, item: WorkingMemoryItem) -> None:
        """Store an item in working memory."""
        if self._ensure_client():
            client = cast(Any, self._client)
            try:
                client.setex(
                    name=item.key,
                    time=item.ttl_seconds or self._ttl_seconds,
                    value=json.dumps(asdict(item), default=str),
                )
                return
            except Exception as exc:  # pragma: no cover - client failure path
                self._logger.warning(
                    "Redis store failed (%s); switching to in-memory fallback.", exc
                )
                self._client = None

        self._fallback[item.key] = item

    def get(self, key: str) -> Optional[WorkingMemoryItem]:
        """Retrieve an item from working memory."""
        if self._ensure_client():
            client = cast(Any, self._client)
            try:
                payload_bytes = client.get(key)
                if payload_bytes is None:
                    return None
                data = cast(
                    Dict[str, object], json.loads(payload_bytes.decode("utf-8"))
                )
                key_value = str(data.get("key", ""))
                payload_value = cast(Dict[str, object], data.get("payload", {}))
                ttl_value_raw = data.get("ttl_seconds", self._ttl_seconds)
                ttl_value = (
                    int(ttl_value_raw)
                    if isinstance(ttl_value_raw, (int, float))
                    else self._ttl_seconds
                )
                return WorkingMemoryItem(
                    key=key_value,
                    payload=payload_value,
                    ttl_seconds=ttl_value,
                    created_at=self._coerce_timestamp(data.get("created_at")),
                )
            except Exception as exc:  # pragma: no cover
                self._logger.warning(
                    "Redis retrieval failed (%s); falling back to in-memory store.",
                    exc,
                )
                self._client = None

        item = self._fallback.get(key)
        if item is not None and self._remaining_ttl_seconds(item) == 0:
            self._fallback.pop(key, None)
            return None
        return item

    def delete(self, key: str) -> None:
        """Remove an item from working memory if present."""
        if self._ensure_client():
            client = cast(Any, self._client)
            try:
                client.delete(key)
                return
            except Exception as exc:  # pragma: no cover
                self._logger.warning(
                    "Redis deletion failed (%s); removing item from fallback store.",
                    exc,
                )
                self._client = None

        self._fallback.pop(key, None)

    def list_items(self, pattern: str = "*") -> List[WorkingMemoryItem]:
        """Return working memory items matching the given pattern."""
        if self._ensure_client():
            client = cast(Any, self._client)
            try:
                items: List[WorkingMemoryItem] = []
                for key in client.scan_iter(match=pattern):
                    payload_bytes = client.get(key)
                    if not payload_bytes:
                        continue
                    data = cast(
                        Dict[str, object], json.loads(payload_bytes.decode("utf-8"))
                    )
                    key_value = (
                        key.decode("utf-8") if isinstance(key, bytes) else str(key)
                    )
                    payload_value = cast(Dict[str, object], data.get("payload", {}))
                    ttl_raw = data.get("ttl_seconds", self._ttl_seconds)
                    ttl_value = (
                        int(ttl_raw)
                        if isinstance(ttl_raw, (int, float))
                        else self._ttl_seconds
                    )
                    items.append(
                        WorkingMemoryItem(
                            key=key_value,
                            payload=payload_value,
                            ttl_seconds=ttl_value,
                            created_at=self._coerce_timestamp(data.get("created_at")),
                        )
                    )
                return items
            except Exception as exc:  # pragma: no cover
                self._logger.warning(
                    "Redis enumeration failed (%s); returning fallback store state.",
                    exc,
                )
                self._client = None

        for key, item in list(self._fallback.items()):
            if self._remaining_ttl_seconds(item) == 0:
                self._fallback.pop(key, None)
        return list(self._fallback.values())

    @staticmethod
    def _coerce_timestamp(value: Optional[object]) -> datetime:
        """Coerce stored timestamps into timezone-aware datetimes."""
        if isinstance(value, datetime):
            return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        if isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(value)
            except ValueError:
                return datetime.now(timezone.utc)
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc)

    @staticmethod
    def coerce_timestamp(value: Optional[object]) -> datetime:
        """Expose timestamp coercion for store adapters."""
        return RedisMemoryStore._coerce_timestamp(value)

    def _remaining_ttl_seconds(self, item: WorkingMemoryItem) -> int:
        created_at = item.created_at
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        expires_at = created_at + timedelta(
            seconds=item.ttl_seconds or self._ttl_seconds
        )
        return max(0, ceil((expires_at - datetime.now(timezone.utc)).total_seconds()))

    def _migrate_fallback(self, client: Any) -> bool:
        for key, item in list(self._fallback.items()):
            ttl_seconds = self._remaining_ttl_seconds(item)
            if ttl_seconds == 0:
                self._fallback.pop(key, None)
                continue
            try:
                client.setex(
                    name=key,
                    time=ttl_seconds,
                    value=json.dumps(asdict(item), default=str),
                )
            except Exception as exc:  # pragma: no cover - runtime client failure
                self._logger.warning("Redis fallback migration failed (%s).", exc)
                self._client = None
                return False
            self._fallback.pop(key, None)
        return True

    def _initialise_client(self) -> None:
        """Initialise the Redis client if the dependency is available."""
        try:
            self._client = self._attempt_connect()
        except Exception as exc:  # pragma: no cover - runtime environment dependent
            self._logger.error(
                "Redis connection failed during initialisation (%s); using in-memory fallback.",
                exc,
            )
            self._client = None

    def _attempt_connect(self) -> Optional[Any]:
        if redis_module is None:
            return None
        client = redis_module.Redis(
            host=self._host,
            port=self._port,
            db=self._db,
            socket_timeout=2,
        )
        client.ping()
        return client

    def _ensure_client(self) -> bool:
        """Ensure a live Redis client is available, reconnecting if needed."""
        if redis_module is None:
            return False
        if self._client is None:
            try:
                self._client = self._attempt_connect()
                if self._client is None or not self._migrate_fallback(self._client):
                    return False
            except Exception as exc:  # pragma: no cover - runtime dependent
                self._logger.debug("Redis reconnect attempt failed: %s", exc)
                self._client = None
                return False
        return self._client is not None


EmbeddingFunction = Callable[[Sequence[str]], List[List[float]]]


class LongTermMemoryStore:
    """Persist episodic, semantic, review, and analytics records."""

    def __init__(self, config: AppConfig) -> None:
        storage_cfg = config.memory.chromadb
        self._logger = logging.getLogger("drm.memory.long_term")
        self._collection: SQLiteMemoryCollection | None = None
        self._fallback: Dict[str, Dict[str, Dict[str, object]]] = {
            "episodic": {},
            "semantic": {},
            "review": {},
            "analytics": {},
        }
        self._embedding_fn: EmbeddingFunction | None = None

        try:
            self._collection = SQLiteMemoryCollection(
                Path(storage_cfg.persist_directory), storage_cfg.collection
            )
        except (OSError, sqlite3.Error) as exc:
            self._logger.error(
                "SQLite memory unavailable (error_type=%s); falling back to in-memory store.",
                type(exc).__name__,
            )
            return

        self._embedding_fn = self._build_embedding_function(config)

    @property
    def is_durable(self) -> bool:
        """Return whether long-term records currently write to SQLite."""
        return self._collection is not None

    def _build_embedding_function(self, config: AppConfig) -> EmbeddingFunction | None:
        embedding_cfg = config.embedding
        if embedding_cfg is None:
            return None

        provider = embedding_cfg.provider.lower()
        if provider == "azure":
            return self._build_azure_embedding_function(embedding_cfg)

        self._logger.warning(
            "Embedding provider '%s' not supported; using text search.", provider
        )
        return None

    def _build_azure_embedding_function(
        self, embedding_cfg: EmbeddingConfig
    ) -> EmbeddingFunction | None:
        """Return an embedding function compatible with Azure OpenAI."""
        api_key = os.getenv("AZURE_OPENAI_API_KEY")
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT") or os.getenv(
            "AZURE_OPENAI_API_BASE"
        )
        api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2025-04-01-preview")
        deployment_name = os.getenv(
            "AZURE_OPENAI_EMBEDDING_DEPLOYMENT", embedding_cfg.model
        )

        missing = [
            name
            for name, value in [
                ("AZURE_OPENAI_API_KEY", api_key),
                ("AZURE_OPENAI_ENDPOINT / AZURE_OPENAI_API_BASE", endpoint),
            ]
            if not value
        ]
        if missing:
            self._logger.warning(
                "Azure embedding credentials missing (%s); using text search.",
                ", ".join(missing),
            )
            return None

        if endpoint is None:
            return None

        if AzureOpenAI is None:
            self._logger.warning(
                "openai Azure client unavailable; install the 'openai' package to enable embeddings."
            )
            return None

        try:
            endpoint_str = endpoint.rstrip("/")
            client = AzureOpenAI(
                api_key=api_key,
                api_version=api_version,
                azure_endpoint=endpoint_str,
            )
        except Exception as exc:  # pragma: no cover
            self._logger.error(
                "Failed to initialise Azure OpenAI client (error_type=%s); using text search.",
                type(exc).__name__,
            )
            return None

        class AzureEmbeddingFunction:
            """Generate embeddings through the configured Azure deployment."""

            def __init__(self, azure_client: Any, deployment: str) -> None:
                self._client = azure_client
                self._deployment = deployment

            def __call__(self, input: Sequence[str]) -> List[List[float]]:
                payload = list(input)
                try:
                    with log_span(
                        "embedding.azure",
                        count=len(payload),
                        deployment=self._deployment,
                    ):
                        response = self._client.embeddings.create(
                            model=self._deployment,
                            input=payload,
                        )
                    emit_metric(
                        "embedding.azure.request",
                        value=len(payload) or 1,
                        deployment=self._deployment,
                    )
                    return [
                        item.embedding
                        for item in sorted(response.data, key=lambda item: item.index)
                    ]
                except Exception as exc:  # pragma: no cover
                    raise MemoryError(
                        "Azure embedding request failed "
                        f"(error_type={type(exc).__name__})."
                    ) from None

        return AzureEmbeddingFunction(client, deployment_name)

    def _store_in_collection(
        self, layer: str, entry_id: str, payload: Dict[str, object]
    ) -> None:
        """Store a record in SQLite, falling back when storage is inaccessible."""
        if self._collection is None:
            self._fallback[layer][entry_id] = dict(payload)
            return

        document = json.dumps(payload, default=str)
        try:
            vector = self._embed([document])[0] if self._embedding_fn else None
            embedding = json.dumps(vector) if vector is not None else None
            self._collection.upsert(layer, entry_id, document, embedding)
        except Exception as exc:
            if isinstance(exc, PermissionError) or (
                isinstance(exc, sqlite3.OperationalError)
                and (getattr(exc, "sqlite_errorcode", 0) & 0xFF)
                in {sqlite3.SQLITE_READONLY, sqlite3.SQLITE_PERM}
            ):
                self._logger.warning(
                    "SQLite memory unavailable (error_type=%s); reverting to in-memory store.",
                    type(exc).__name__,
                )
                self._collection = None
                self._fallback[layer][entry_id] = dict(payload)
                return
            raise MemoryError(
                f"Failed to persist {layer} memory entry "
                f"(error_type={type(exc).__name__})."
            ) from None

    def _embed(self, documents: Sequence[str]) -> List[List[float]]:
        if self._embedding_fn is None:
            raise ValueError("Embedding provider is unavailable.")
        vectors = self._embedding_fn(documents)
        if len(vectors) != len(documents) or any(
            not vector or not all(isfinite(value) for value in vector)
            for vector in vectors
        ):
            raise ValueError("Embedding provider returned invalid vectors.")
        return vectors

    def add_episodic(self, entry: EpisodicMemoryEntry) -> None:
        """Persist an episodic memory entry."""
        self._store_in_collection("episodic", entry.id, asdict(entry))

    def add_semantic(self, node: SemanticNode) -> None:
        """Persist a semantic concept node."""
        self._store_in_collection("semantic", node.id, asdict(node))

    def add_review(self, record: ReviewRecord) -> None:
        """Persist a review record entry."""
        self._store_in_collection("review", record.id, asdict(record))

    def add_drift_analytics(self, record: DriftAnalyticsRecord) -> None:
        """Persist controller drift analytics for trend analysis."""
        self._store_in_collection("analytics", record.id, asdict(record))

    @staticmethod
    def _decode_document(document: str) -> Dict[str, object]:
        payload = json.loads(document)
        if not isinstance(payload, dict):
            raise ValueError("Expected a memory record.")
        return cast(Dict[str, object], payload)

    def get_semantic(self, node_id: str) -> Optional[Dict[str, object]]:
        """Return a semantic node payload by identifier if available."""
        if self._collection is None:
            record = self._fallback["semantic"].get(node_id)
            return dict(record) if record is not None else None

        try:
            document = self._collection.get("semantic", node_id)
            return self._decode_document(document) if document is not None else None
        except Exception as exc:
            raise MemoryError(
                f"Failed to fetch semantic node (error_type={type(exc).__name__})."
            ) from None

    def list_layer(self, layer: str) -> List[Dict[str, object]]:
        """Return layer payloads from the available store, ordered oldest to newest."""
        if self._collection is None:
            return self._sort_layer_payloads(
                layer, list(self._fallback[layer].values())
            )

        try:
            documents = self._collection.list_documents(layer)
            return self._sort_layer_payloads(
                layer, [self._decode_document(document) for document in documents]
            )
        except Exception as exc:
            raise MemoryError(
                f"Failed to query {layer} memory (error_type={type(exc).__name__})."
            ) from None

    @staticmethod
    def _sort_layer_payloads(
        layer: str,
        items: Sequence[Dict[str, object]],
    ) -> List[Dict[str, object]]:
        """Return payloads in deterministic chronological order for each layer."""
        timestamp_field = (
            "timestamp" if layer in {"episodic", "semantic"} else "created_at"
        )
        return sorted(
            items,
            key=lambda item: RedisMemoryStore.coerce_timestamp(
                item.get(timestamp_field)
            ),
        )

    def query_layer(
        self, layer: str, query: str, limit: int
    ) -> List[Dict[str, object]]:
        """Return layer entries relevant to *query*, preferring semantic search."""
        limit = max(1, limit)
        normalized_query = query.strip()
        if not normalized_query:
            items = self.list_layer(layer)
            return items[-limit:] if limit < len(items) else items

        if self._collection is not None and self._embedding_fn is not None:
            try:
                return self._vector_search(
                    self._collection, layer, normalized_query, limit
                )
            except Exception as exc:
                self._logger.warning(
                    "SQLite vector search failed (error_type=%s); using text search.",
                    type(exc).__name__,
                )

        return self._fallback_search(self.list_layer(layer), normalized_query, limit)

    def _vector_search(
        self, collection: SQLiteMemoryCollection, layer: str, query: str, limit: int
    ) -> List[Dict[str, object]]:
        entries = collection.list_vectors(layer)
        if not entries:
            return []

        query_vector = self._embed([query])[0]
        missing = [
            (entry_id, doc) for entry_id, doc, vector in entries if vector is None
        ]
        filled: Dict[str, List[float]] = {}
        batch_size = 32
        for offset in range(0, len(missing), batch_size):
            batch = missing[offset : offset + batch_size]
            vectors = self._embed([doc for _, doc in batch])
            if any(len(vector) != len(query_vector) for vector in vectors):
                raise ValueError("Embedding dimensions differ.")
            collection.save_vectors(
                layer,
                [
                    (entry_id, doc, json.dumps(vector))
                    for (entry_id, doc), vector in zip(batch, vectors, strict=True)
                ],
            )
            filled.update(
                (entry_id, vector)
                for (entry_id, _), vector in zip(batch, vectors, strict=True)
            )

        ranked: List[Tuple[float, str]] = []
        for entry_id, document, embedding in entries:
            vector = (
                filled[entry_id]
                if embedding is None
                else cast(List[float], json.loads(embedding))
            )
            distance = sum(
                (left - right) ** 2
                for left, right in zip(query_vector, vector, strict=True)
            )
            ranked.append((distance, document))
        ranked.sort(key=lambda item: item[0])
        return [
            {
                **self._decode_document(document),
                "_score": round(1.0 / (1.0 + distance), 6),
            }
            for distance, document in ranked[:limit]
        ]

    @staticmethod
    def _fallback_search(
        storage: Sequence[Dict[str, object]],
        query: str,
        limit: int,
    ) -> List[Dict[str, object]]:
        query_lower = query.lower()
        scored: List[Tuple[float, Dict[str, object]]] = []
        for payload in storage:
            text = json.dumps(payload, default=str).lower()
            if not text:
                continue
            similarity = SequenceMatcher(None, query_lower, text[:2048]).ratio()
            if query_lower in text:
                similarity += 0.5
            if similarity <= 0.05:
                continue
            candidate = dict(payload)
            score = round(similarity, 6)
            candidate["_score"] = score
            scored.append((score, candidate))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:limit]]


class MemoryManager:
    """Coordinates memory interactions across layers."""

    def __init__(self, config: AppConfig) -> None:
        self._redis_store = RedisMemoryStore(config)
        self._long_term_store = LongTermMemoryStore(config)
        self._logger = LOGGER
        self._revision_logger = MemoryRevisionLogger()

    @property
    def long_term_memory_is_durable(self) -> bool:
        """Return whether episodic, semantic, review, and analytics writes persist."""
        return self._long_term_store.is_durable

    def put_working_item(self, item: WorkingMemoryItem) -> None:
        """Store a working memory item with error handling."""
        self._logger.debug("Storing working memory item %s", item.key)
        payload = asdict(item)
        with log_span("memory.put_working", key=item.key):
            self._redis_store.put(item)
            self._revision_logger.log("working", item.key, payload)
        emit_metric("memory.write", layer="working")
        self._publish_metrics_snapshot()

    def get_working_item(self, key: str) -> Optional[WorkingMemoryItem]:
        """Retrieve a working memory item if present."""
        self._logger.debug("Retrieving working memory item %s", key)
        return self._redis_store.get(key)

    def record_episodic(self, entry: EpisodicMemoryEntry) -> None:
        """Append a new episodic memory entry."""
        self._logger.debug("Recording episodic memory %s", entry.id)
        entry_dict = asdict(entry)
        with log_span("memory.record_episodic", id=entry.id):
            self._long_term_store.add_episodic(entry)
            self._revision_logger.log("episodic", entry.id, entry_dict)
        emit_metric("memory.write", layer="episodic")
        self._publish_metrics_snapshot()

    def record_semantic(self, node: SemanticNode) -> None:
        """Append a new semantic node."""
        self._logger.debug("Recording semantic node %s", node.id)
        node_dict = asdict(node)
        with log_span("memory.record_semantic", id=node.id):
            self._long_term_store.add_semantic(node)
            self._revision_logger.log("semantic", node.id, node_dict)
        emit_metric("memory.write", layer="semantic")
        self._publish_metrics_snapshot()

    def record_review(self, record: ReviewRecord) -> None:
        """Persist a review record after task execution."""
        self._logger.debug("Recording review %s", record.id)
        record_dict = asdict(record)
        with log_span("memory.record_review", id=record.id):
            self._long_term_store.add_review(record)
            self._revision_logger.log("review", record.id, record_dict)
        emit_metric("memory.write", layer="review")
        publish_event("review.recorded", review=record_dict)
        self._publish_metrics_snapshot()

    def record_drift_analytics(self, record: DriftAnalyticsRecord) -> None:
        """Persist controller drift analytics for longitudinal queries."""
        self._logger.debug("Recording drift analytics %s", record.id)
        record_dict = asdict(record)
        with log_span("memory.record_drift_analytics", id=record.id):
            self._long_term_store.add_drift_analytics(record)
            self._revision_logger.log("analytics", record.id, record_dict)
        emit_metric("memory.write", layer="analytics")
        publish_event("controller.analytics.persisted", analytics=record_dict)
        self._publish_metrics_snapshot()

    def get_semantic_node(self, node_id: str) -> Optional[SemanticNode]:
        """Return a semantic node by id, or None when unavailable."""
        payload = self._long_term_store.get_semantic(node_id)
        if payload is None:
            return None
        return self._hydrate_semantic(payload)

    def list_semantic_nodes(self, limit: Optional[int] = None) -> List[SemanticNode]:
        """Return semantic nodes ordered by timestamp ascending, optionally limited."""
        payloads = self._long_term_store.list_layer("semantic")
        nodes: List[SemanticNode] = []
        for payload in payloads:
            node = self._hydrate_semantic(payload)
            if node is not None:
                nodes.append(node)
        nodes.sort(key=lambda item: item.timestamp)
        if limit is not None:
            if limit <= 0:
                return []
            return nodes[-limit:]
        return nodes

    def list_drift_analytics(self, limit: int = 50) -> List[DriftAnalyticsRecord]:
        """Return recent drift analytics records ordered by timestamp."""
        payloads = self._long_term_store.list_layer("analytics")
        records: List[DriftAnalyticsRecord] = []
        for payload in payloads:
            record = self._hydrate_drift_analytics(payload)
            if record is not None:
                records.append(record)
        records.sort(key=lambda item: item.created_at)
        if limit <= 0:
            return []
        return records[-limit:]

    def link_semantic_nodes(
        self, source_id: str, target_id: str, weight: float = 0.5
    ) -> None:
        """Create or update a bidirectional relation between semantic nodes."""
        if source_id == target_id:
            return

        source = self.get_semantic_node(source_id)
        target = self.get_semantic_node(target_id)
        if source is None or target is None:
            self._logger.debug(
                "Unable to link semantic nodes %s -> %s: missing node.",
                source_id,
                target_id,
            )
            return

        weight_clamped = max(0.0, min(1.0, float(weight)))
        updated = False

        forward_key = f"{SEMANTIC_NODE_PREFIX}{target.id}"
        previous_forward = source.relations.get(forward_key)
        if previous_forward is None:
            source.relations[forward_key] = weight_clamped
            updated = True
        else:
            try:
                if abs(float(previous_forward) - weight_clamped) > 1e-6:
                    source.relations[forward_key] = weight_clamped
                    updated = True
            except (TypeError, ValueError):
                source.relations[forward_key] = weight_clamped
                updated = True

        reverse_key = f"{SEMANTIC_NODE_PREFIX}{source.id}"
        previous_reverse = target.relations.get(reverse_key)
        if previous_reverse is None:
            target.relations[reverse_key] = weight_clamped
            updated = True
        else:
            try:
                if abs(float(previous_reverse) - weight_clamped) > 1e-6:
                    target.relations[reverse_key] = weight_clamped
                    updated = True
            except (TypeError, ValueError):
                target.relations[reverse_key] = weight_clamped
                updated = True

        if not updated:
            return

        self.record_semantic(source)
        self.record_semantic(target)
        emit_metric(
            "memory.semantic.link",
            layer="semantic",
            source=source.id,
            target=target.id,
        )

    def get_semantic_neighbors(
        self,
        node_id: str,
        limit: int = 5,
    ) -> List[Tuple[SemanticNode, float]]:
        """Return neighbours for a semantic node ordered by relation weight."""
        node = self.get_semantic_node(node_id)
        if node is None:
            return []

        neighbours: List[Tuple[SemanticNode, float]] = []
        for relation_key, weight_raw in node.relations.items():
            if not relation_key.startswith(SEMANTIC_NODE_PREFIX):
                continue
            target_id = relation_key[len(SEMANTIC_NODE_PREFIX) :]
            neighbour = self.get_semantic_node(target_id)
            if neighbour is None:
                continue
            try:
                weight_value = float(weight_raw)
            except (TypeError, ValueError):
                continue
            neighbours.append((neighbour, weight_value))

        neighbours.sort(key=lambda item: item[1], reverse=True)
        if limit >= 0:
            return neighbours[:limit]
        return neighbours

    def list_layer(self, layer: str) -> List[Dict[str, object]]:
        """List stored items for the requested layer."""
        if layer not in {"episodic", "semantic", "review", "analytics"}:
            raise MemoryError(f"Unsupported memory layer requested: {layer}")
        return self._long_term_store.list_layer(layer)

    def query_layer(
        self, layer: str, query: str, limit: int = 5
    ) -> List[Dict[str, object]]:
        """Search stored items for the requested layer."""
        if layer not in {"episodic", "semantic", "review", "analytics"}:
            raise MemoryError(f"Unsupported memory layer requested: {layer}")
        return self._long_term_store.query_layer(layer, query, limit)

    def list_working_items(self, pattern: str = "*") -> List[WorkingMemoryItem]:
        """List working memory records for UI inspection."""
        return self._redis_store.list_items(pattern)

    def get_revision_history(self, limit: int = 20) -> List[Dict[str, object]]:
        """Return the latest revision entries for audit or rollback tooling."""
        return self._revision_logger.history(limit)

    def verify_revision_log(self, limit_revision: Optional[int] = None) -> bool:
        """Validate stored revision hash chain integrity."""
        return self._revision_logger.verify(limit_revision)

    def replay_revision_state(
        self, layer: str, limit_revision: Optional[int] = None
    ) -> List[Dict[str, object]]:
        """Reconstruct the best-known state for *layer* up to *limit_revision*."""
        if layer not in {"episodic", "semantic", "review", "analytics", "working"}:
            raise MemoryError(f"Unsupported revision replay layer: {layer}")
        return self._revision_logger.replay_layer(layer, limit_revision)

    def truncate_working_memory(self, max_items: int) -> int:
        """Trim working memory to at most *max_items* entries, oldest first."""
        if max_items <= 0:
            return 0

        items = self._redis_store.list_items()
        if len(items) <= max_items:
            return 0

        items.sort(key=lambda item: item.created_at)
        excess = len(items) - max_items
        pruned = 0
        with log_span(
            "memory.truncate_working",
            total=len(items),
            limit=max_items,
        ):
            for item in items[:excess]:
                try:
                    self._redis_store.delete(item.key)
                except MemoryError as exc:
                    self._logger.error(
                        "Failed to prune working memory %s: %s", item.key, exc
                    )
                    continue
                self._revision_logger.log(
                    "working",
                    item.key,
                    {
                        "action": "delete",
                        "reason": "drift_mitigation",
                        "created_at": item.created_at.isoformat(),
                    },
                )
                pruned += 1

        if pruned:
            self._logger.info(
                "Pruned %s working memory entries (limit=%s).",
                pruned,
                max_items,
            )
            emit_metric("memory.working.pruned", value=pruned)
        return pruned

    def decay_semantic_relations(self, decay: float) -> int:
        """Decay semantic relation weights to dampen stale context."""
        if decay <= 0:
            return 0
        if decay >= 1.0:
            return 0

        updated = 0
        nodes = self.list_semantic_nodes()
        with log_span(
            "memory.decay_semantic_relations",
            nodes=len(nodes),
            decay=decay,
        ):
            for node in nodes:
                changed = False
                for relation_key in list(node.relations.keys()):
                    if not relation_key.startswith(SEMANTIC_NODE_PREFIX):
                        continue
                    raw_weight = node.relations[relation_key]
                    try:
                        new_weight = float(raw_weight) * decay
                    except (TypeError, ValueError):
                        del node.relations[relation_key]
                        changed = True
                        continue
                    if new_weight < SEMANTIC_RELATION_MIN_THRESHOLD:
                        del node.relations[relation_key]
                        changed = True
                    else:
                        new_weight = round(new_weight, 4)
                        if abs(new_weight - float(raw_weight)) > 1e-5:
                            node.relations[relation_key] = new_weight
                            changed = True
                if changed:
                    updated += 1
                    try:
                        self.record_semantic(node)
                    except MemoryError as exc:
                        self._logger.error(
                            "Failed to persist decayed relations for %s: %s",
                            node.id,
                            exc,
                        )

        if updated:
            self._logger.info(
                "Decayed semantic relations for %s nodes (decay=%.2f).",
                updated,
                decay,
            )
            emit_metric("memory.semantic.decayed_nodes", value=updated, decay=decay)
        return updated

    def apply_drift_mitigation(
        self,
        *,
        task_id: Optional[str] = None,
        max_working_items: int = MAX_WORKING_MEMORY_ITEMS,
        relation_decay: float = SEMANTIC_RELATION_DECAY,
    ) -> Dict[str, object]:
        """Apply drift mitigation heuristics and return a summary of actions."""

        summary: Dict[str, object] = {}

        with log_span(
            "memory.apply_drift_mitigation",
            task_id=task_id or "n/a",
            max_working=max_working_items,
            relation_decay=relation_decay,
        ):
            pruned = self.truncate_working_memory(max_working_items)
            if pruned:
                summary["working_pruned"] = pruned

            if relation_decay < 1.0:
                decayed = self.decay_semantic_relations(relation_decay)
                if decayed:
                    summary["semantic_nodes_updated"] = decayed

        context = f" for task {task_id}" if task_id else ""
        if summary:
            self._logger.info("Drift mitigation applied%s: %s", context, summary)
            emit_metric("memory.drift.mitigation", value=1, **summary)
            publish_event(
                "memory.drift.mitigation",
                summary=summary,
                task_id=task_id or "n/a",
            )
        else:
            self._logger.debug("Drift mitigation produced no changes%s.", context)

        self._publish_metrics_snapshot()
        return summary

    def snapshot_metrics(self) -> Dict[str, object]:
        """Snapshot counts across memory layers for telemetry."""
        metrics: Dict[str, object] = {}
        working_items: List[WorkingMemoryItem] = []
        try:
            working_items = self.list_working_items()
            metrics["working_items"] = len(working_items)
            metrics["drift_advisories"] = sum(
                1 for item in working_items if item.key.endswith(":drift")
            )
        except Exception as exc:  # pragma: no cover - defensive path
            self._logger.debug(
                "Unable to enumerate working memory for metrics: %s", exc
            )

        for layer in ("episodic", "semantic", "review", "analytics"):
            key = f"{layer}_records"
            try:
                metrics[key] = len(self.list_layer(layer))
            except MemoryError as exc:
                self._logger.debug(
                    "Unable to enumerate %s layer for metrics: %s", layer, exc
                )

        return metrics

    def _publish_metrics_snapshot(self) -> None:
        try:
            metrics = self.snapshot_metrics()
        except Exception as exc:  # pragma: no cover - defensive path
            self._logger.debug("Skipping telemetry metrics snapshot: %s", exc)
            return
        if metrics:
            publish_event("memory.metrics", payload=metrics)

    def _hydrate_semantic(self, payload: Dict[str, object]) -> Optional[SemanticNode]:
        try:
            node_id = str(payload["id"])
            label = str(payload.get("label", "")).strip()
            definition = str(payload.get("definition", "")).strip()
        except KeyError:
            self._logger.debug("Semantic payload missing fields: %s", payload)
            return None

        timestamp = RedisMemoryStore.coerce_timestamp(payload.get("timestamp"))

        sources_raw = payload.get("sources", [])
        if isinstance(sources_raw, list):
            sources = [str(item) for item in cast(List[object], sources_raw)]
        elif sources_raw:
            sources = [str(sources_raw)]
        else:
            sources = []

        relations_raw = payload.get("relations", {})
        relations: Dict[str, float] = {}
        if isinstance(relations_raw, dict):
            relations_mapping = cast(Dict[object, object], relations_raw)
            for key, value in relations_mapping.items():
                key_str = str(key)
                if not isinstance(value, (str, int, float)):
                    continue
                try:
                    relations[key_str] = float(value)
                except ValueError:
                    continue

        return SemanticNode(
            id=node_id,
            label=label,
            definition=definition,
            sources=sources,
            timestamp=timestamp,
            relations=relations,
        )

    def _hydrate_drift_analytics(
        self, payload: Dict[str, object]
    ) -> Optional[DriftAnalyticsRecord]:
        try:
            record_id = str(payload["id"])
        except KeyError:
            self._logger.debug("Analytics payload missing identifier: %s", payload)
            return None

        task_reference = str(payload.get("task_reference") or "unknown")
        workflow = str(payload.get("workflow") or "unknown")

        latency = self._coerce_float(payload.get("latency_seconds"), default=0.0)

        verdict = str(payload.get("verdict") or "unknown")

        slo_raw = payload.get("slo_breaches", [])
        if isinstance(slo_raw, (list, tuple, set)):
            slo_items = cast(Iterable[object], slo_raw)
            slo_breaches = tuple(str(item) for item in slo_items)
        elif slo_raw:
            slo_breaches = (str(slo_raw),)
        else:
            slo_breaches = ()

        advisory_raw = payload.get("drift_advisory")
        drift_advisory = None if advisory_raw is None else str(advisory_raw)

        biases_raw = payload.get("workflow_biases", {})
        workflow_biases: Dict[str, float] = {}
        if isinstance(biases_raw, dict):
            biases_mapping = cast(Dict[object, object], biases_raw)
            for key, value in biases_mapping.items():
                if not isinstance(value, (str, int, float)):
                    continue
                try:
                    workflow_biases[str(key)] = float(value)
                except ValueError:
                    continue

        mitigation_raw = payload.get("mitigation_plan", {})
        if isinstance(mitigation_raw, dict):
            mitigation_plan = cast(Dict[str, object], mitigation_raw)
        elif mitigation_raw is None:
            mitigation_plan = {}
        else:
            mitigation_plan = {"value": mitigation_raw}

        created_at = RedisMemoryStore.coerce_timestamp(payload.get("created_at"))

        return DriftAnalyticsRecord(
            id=record_id,
            task_reference=task_reference,
            workflow=workflow,
            latency_seconds=latency,
            verdict=verdict,
            slo_breaches=slo_breaches,
            drift_advisory=drift_advisory,
            workflow_biases=workflow_biases,
            mitigation_plan=mitigation_plan,
            created_at=created_at,
        )

    @staticmethod
    def _score_from_payload(payload: Dict[str, object]) -> float:
        """Return a sortable score from a JSON-like payload."""
        return MemoryManager._coerce_float(payload.get("_score"), default=0.0)

    @staticmethod
    def _coerce_float(value: object, *, default: float) -> float:
        """Convert scalar JSON values to float with a safe default."""
        if isinstance(value, (str, int, float)):
            try:
                return float(value)
            except ValueError:
                return default
        return default
