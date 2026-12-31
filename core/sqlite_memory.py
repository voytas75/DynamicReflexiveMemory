"""SQLite persistence for long-term memory and import from ChromaDB 0.5."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import cast


class SQLiteMemoryCollection:
    """Store each configured collection in a shared, local SQLite database."""

    def __init__(self, directory: Path, name: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._path = directory / "drm_memory.sqlite3"
        self._name = name
        with closing(sqlite3.connect(self._path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS memory (
                    collection TEXT NOT NULL,
                    layer TEXT NOT NULL,
                    entry_id TEXT NOT NULL,
                    document TEXT NOT NULL,
                    embedding TEXT,
                    PRIMARY KEY (collection, layer, entry_id)
                )
                """
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS chroma_import (collection TEXT PRIMARY KEY)"
            )
            legacy = directory / "chroma.sqlite3"
            if (
                db.execute(
                    "SELECT 1 FROM chroma_import WHERE collection = ?", (self._name,)
                ).fetchone()
                is None
            ):
                self._import_chroma(db, legacy)

    def _import_chroma(self, db: sqlite3.Connection, path: Path) -> None:
        try:
            path.stat()
        except FileNotFoundError:
            return
        # Read document metadata only. Chroma's index files are never loaded.
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as legacy:
            legacy.execute("PRAGMA trusted_schema = OFF")
            rows = legacy.execute(
                """
                SELECT layer.string_value, entry.embedding_id, doc.string_value
                FROM collections AS col
                JOIN databases AS database ON database.id = col.database_id
                JOIN segments AS segment ON segment.collection = col.id
                JOIN embeddings AS entry ON entry.segment_id = segment.id
                JOIN embedding_metadata AS doc
                    ON doc.id = entry.id AND doc.key = 'chroma:document'
                JOIN embedding_metadata AS layer
                    ON layer.id = entry.id AND layer.key = 'layer'
                WHERE col.name = ? AND segment.scope = 'METADATA'
                    AND database.name = 'default_database'
                    AND database.tenant_id = 'default_tenant'
                    AND layer.string_value IN ('episodic', 'semantic', 'review', 'analytics')
                    AND doc.string_value IS NOT NULL
                """,
                (self._name,),
            )
            for row in rows:
                layer, legacy_id, document = cast(tuple[str, str, str], row)
                prefix = f"{layer}:"
                if legacy_id.startswith(prefix):
                    db.execute(
                        "INSERT INTO memory VALUES (?, ?, ?, ?, NULL) "
                        "ON CONFLICT (collection, layer, entry_id) DO NOTHING",
                        (self._name, layer, legacy_id.removeprefix(prefix), document),
                    )
        db.execute("INSERT INTO chroma_import VALUES (?)", (self._name,))

    def upsert(
        self, layer: str, entry_id: str, document: str, embedding: str | None
    ) -> None:
        with closing(sqlite3.connect(self._path)) as db, db:
            db.execute(
                """
                INSERT INTO memory VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (collection, layer, entry_id) DO UPDATE SET
                    document = excluded.document, embedding = excluded.embedding
                """,
                (self._name, layer, entry_id, document, embedding),
            )

    def get(self, layer: str, entry_id: str) -> str | None:
        with closing(sqlite3.connect(self._path)) as db:
            row = cast(
                tuple[str] | None,
                db.execute(
                    "SELECT document FROM memory WHERE collection = ? AND layer = ? "
                    "AND entry_id = ?",
                    (self._name, layer, entry_id),
                ).fetchone(),
            )
            return row[0] if row is not None else None

    def list_documents(self, layer: str) -> list[str]:
        with closing(sqlite3.connect(self._path)) as db:
            rows = cast(
                list[tuple[str]],
                db.execute(
                    "SELECT document FROM memory WHERE collection = ? AND layer = ?",
                    (self._name, layer),
                ).fetchall(),
            )
        return [document for (document,) in rows]

    def list_vectors(self, layer: str) -> list[tuple[str, str, str | None]]:
        with closing(sqlite3.connect(self._path)) as db:
            return cast(
                list[tuple[str, str, str | None]],
                db.execute(
                    "SELECT entry_id, document, embedding FROM memory "
                    "WHERE collection = ? AND layer = ?",
                    (self._name, layer),
                ).fetchall(),
            )

    def save_vectors(self, layer: str, rows: list[tuple[str, str, str]]) -> None:
        """Fill missing embeddings only when the original document still matches."""
        with closing(sqlite3.connect(self._path)) as db, db:
            db.executemany(
                """
                UPDATE memory SET embedding = ?
                WHERE collection = ? AND layer = ? AND entry_id = ?
                    AND document = ? AND embedding IS NULL
                """,
                [
                    (embedding, self._name, layer, entry_id, document)
                    for entry_id, document, embedding in rows
                ],
            )
