"""Remote-database support for the matcher (needs the `jobstore` package).

Imported only when a database is configured or a db:// path is used, so
standalone use needs nothing new.
"""

import sqlite3
from array import array
from pathlib import Path

import jobstore
from jobstore import importer
from jobstore.files import prefetch

_UPSERT = (
    "INSERT INTO embedding_sections (path, start_pos, end_pos, mtime, model, vector) "
    "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (path, start_pos, end_pos, mtime, model) "
    "DO UPDATE SET vector = excluded.vector"
)


def ensure_schema(db) -> None:
    db.ddl(
        "CREATE TABLE IF NOT EXISTS embedding_sections (path TEXT NOT NULL, "
        "start_pos INTEGER NOT NULL, end_pos INTEGER NOT NULL, mtime {bigint} NOT NULL, "
        "model TEXT NOT NULL, vector {blob} NOT NULL, "
        "PRIMARY KEY (path, start_pos, end_pos, mtime, model))"
    )


class RemoteEmbeddingCache:
    """Same interface as EmbeddingCache; all vectors of a model are loaded once."""

    def __init__(self) -> None:
        self.db = jobstore.shared()
        ensure_schema(self.db)
        self._loaded: dict[str, dict[tuple, bytes]] = {}

    def _rows(self, model: str) -> dict[tuple, bytes]:
        if model not in self._loaded:
            self._loaded[model] = {
                (r[0], r[1], r[2], r[3]): bytes(r[4])
                for r in self.db.execute(
                    "SELECT path, start_pos, end_pos, mtime, vector "
                    "FROM embedding_sections WHERE model = ?",
                    (model,),
                )
            }
        return self._loaded[model]

    def get(self, path, start, end, mtime, model):
        blob = self._rows(model).get((path, start, end, mtime))
        if blob is None:
            return None
        vec = array("f")
        vec.frombytes(blob)
        return list(vec)

    def put(self, path, start, end, mtime, model, vector):
        blob = array("f", vector).tobytes()
        self.db.execute(
            "DELETE FROM embedding_sections WHERE path = ? AND model = ? AND mtime <> ?",
            (path, model, mtime),
        )
        self.db.execute(_UPSERT, (path, start, end, mtime, model, blob))
        self._rows(model)[(path, start, end, mtime)] = blob


def prefetch_listings() -> None:
    prefetch("jobs")


def import_local(folder: str | Path = ".", log=print) -> None:
    """Upload embeddings*.sqlite caches, renaming local paths to db:// ones.

    Only vectors of files that the scraper or app already imported are kept;
    anything else is simply embedded again when needed.
    """
    folder = Path(folder)
    db = jobstore.shared()
    importer.ensure_schema(db)
    ensure_schema(db)
    caches = [c for c in sorted(folder.glob("embeddings*.sqlite")) if not importer.done(db, c)]
    if not caches:
        return
    refs = importer.imported_paths(db)
    if not any(ref.startswith("db://jobs/") for ref in refs.values()):
        return  # listings not imported yet: try again next time
    for cache in caches:
        local = sqlite3.connect(cache.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            rows = local.execute(
                "SELECT path, start, end, mtime, model, vector FROM sections"
            ).fetchall()
        finally:
            local.close()
        mapped = []
        for path, *rest in rows:
            ref = refs.get(str((folder / path).resolve()))
            if ref:
                mapped.append((ref, *rest))
        db.executemany(_UPSERT, mapped)
        importer.mark(db, cache)
        log(f"import: {len(mapped)} of {len(rows)} cached embeddings from {cache}")
