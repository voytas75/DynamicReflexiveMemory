"""Regression coverage for SQLite persistence and ChromaDB cutover."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from config.settings import load_app_config
from core.memory_manager import LongTermMemoryStore, MemoryManager
from models.memory import SemanticNode


@pytest.fixture(autouse=True)
def isolate_services(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("core.memory_manager.redis_module", None)
    monkeypatch.setenv("DRM_MEMORY_LOG_PATH", str(tmp_path / "revisions.jsonl"))


def test_reopens_persistent_memory_without_embedding_credentials(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = load_app_config()
    config.memory.chromadb.persist_directory = str(tmp_path)
    monkeypatch.setattr(
        LongTermMemoryStore, "_build_embedding_function", lambda *_: None
    )
    first = MemoryManager(config)
    first.record_semantic(
        SemanticNode(id="concept:sqlite", label="SQLite", definition="Durable memory")
    )
    assert first.long_term_memory_is_durable

    second = MemoryManager(config)
    persisted = second.get_semantic_node("concept:sqlite")
    assert persisted is not None
    assert persisted.definition == "Durable memory"
    assert second.query_layer("semantic", "SQLite", 1)[0]["id"] == "concept:sqlite"


def test_imports_legacy_collection_once_and_rebuilds_vectors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = load_app_config()
    config.memory.chromadb.persist_directory = str(tmp_path)
    config.memory.chromadb.collection = "drm_memory"
    legacy = tmp_path / "chroma.sqlite3"
    _write_legacy_database(legacy)
    before = legacy.read_bytes()

    calls: list[list[str]] = []

    def embed(texts: list[str]) -> list[list[float]]:
        calls.append(list(texts))
        return [[1.0, 0.0] if "apple" in text else [0.0, 1.0] for text in texts]

    monkeypatch.setattr(
        LongTermMemoryStore, "_build_embedding_function", lambda *_: embed
    )
    manager = MemoryManager(config)
    assert manager.long_term_memory_is_durable
    assert manager.get_semantic_node("foreign") is None
    assert manager.get_semantic_node("deleted") is None
    assert [row["id"] for row in manager.list_layer("review")] == ["review-1"]
    assert [row["id"] for row in manager.list_layer("episodic")] == ["episode-1"]
    assert [row["id"] for row in manager.list_layer("analytics")] == ["analysis-1"]
    assert calls == []

    ranked = manager.query_layer("semantic", "apple", 2)
    assert [(row["id"], row["_score"]) for row in ranked] == [
        ("legacy:apple", 1.0),
        ("legacy:pear", 0.333333),
    ]
    assert [len(batch) for batch in calls] == [1, 2]

    manager.record_semantic(
        SemanticNode(id="legacy:apple", label="apple", definition="Updated record")
    )
    calls.clear()
    reopened = MemoryManager(config)
    assert reopened.query_layer("semantic", "apple", 1)[0]["id"] == "legacy:apple"
    assert calls == [["apple"]]
    record = reopened.get_semantic_node("legacy:apple")
    assert record is not None and record.definition == "Updated record"
    assert legacy.read_bytes() == before


def test_failed_import_can_be_retried(tmp_path: Path) -> None:
    config = load_app_config()
    config.embedding = None
    config.memory.chromadb.persist_directory = str(tmp_path)
    config.memory.chromadb.collection = "drm_memory"
    legacy = tmp_path / "chroma.sqlite3"
    legacy.write_text("not SQLite", encoding="utf-8")
    assert not MemoryManager(config).long_term_memory_is_durable

    legacy.unlink()
    _write_legacy_database(legacy)
    reopened = MemoryManager(config)
    assert reopened.long_term_memory_is_durable
    assert reopened.get_semantic_node("legacy:apple") is not None


def _write_legacy_database(path: Path) -> None:
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(
            """
            CREATE TABLE databases(id TEXT, name TEXT, tenant_id TEXT);
            CREATE TABLE collections(id TEXT, name TEXT, database_id TEXT);
            CREATE TABLE segments(id TEXT, scope TEXT, collection TEXT);
            CREATE TABLE embeddings(id INTEGER PRIMARY KEY, segment_id TEXT, embedding_id TEXT);
            CREATE TABLE embedding_metadata(id INTEGER, key TEXT, string_value TEXT);
            INSERT INTO databases VALUES ('default', 'default_database', 'default_tenant');
            INSERT INTO databases VALUES ('other', 'default_database', 'other_tenant');
            INSERT INTO collections VALUES ('drm', 'drm_memory', 'default');
            INSERT INTO collections VALUES ('other', 'drm_memory', 'other');
            INSERT INTO segments VALUES ('drm-metadata', 'METADATA', 'drm');
            INSERT INTO segments VALUES ('other-metadata', 'METADATA', 'other');
            """
        )
        for row_id, segment, layer, entry_id in [
            (1, "drm-metadata", "semantic", "legacy:apple"),
            (2, "drm-metadata", "semantic", "legacy:pear"),
            (3, "other-metadata", "semantic", "foreign"),
            (4, "drm-metadata", "review", "review-1"),
            (5, "drm-metadata", "semantic", "deleted"),
            (6, "drm-metadata", "episodic", "episode-1"),
            (7, "drm-metadata", "analytics", "analysis-1"),
        ]:
            db.execute(
                "INSERT INTO embeddings VALUES (?, ?, ?)",
                (row_id, segment, f"{layer}:{entry_id}"),
            )
            db.execute(
                "INSERT INTO embedding_metadata VALUES (?, 'layer', ?)", (row_id, layer)
            )
            if entry_id != "deleted":
                db.execute(
                    "INSERT INTO embedding_metadata VALUES (?, 'chroma:document', ?)",
                    (row_id, json.dumps({"id": entry_id, "label": entry_id})),
                )
