"""Recherche BM25 sur ``chunks_fts`` et citations déterministes en Python pur.

Les références affichées (``rel_path``, ``section_title``, ``line_start``,
``snippet``, ``score``) sont construites à partir de SQLite puis revérifiées
sur disque : aucun LLM n'invente de lien.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from .indexer import open_db

#: Tokens : suites de lettres (accents conservés) ou suites de chiffres.
_TOKEN_RE = re.compile(r"[^\W\d_]+|\d+", re.UNICODE)

#: Rayon (caractères) de l'extrait autour du premier terme rencontré.
SNIPPET_RADIUS = 90


@dataclass
class Hit:
    """Référence exacte et vérifiable vers une section du coffre."""

    rel_path: str
    section_title: str
    line_start: int
    snippet: str
    score: float

    def as_dict(self) -> dict:
        return asdict(self)


def sanitize_query(raw: str) -> str:
    """Transforme n'importe quelle saisie en requête FTS5 valide.

    Les opérateurs et caractères spéciaux (``--preflight``, ``524``, ``"``,
    ``*``, ``:``…) ne atteignent jamais le moteur en brut : seuls des tokens
    entre guillemets, reliés par ``OR``. Retourne ``""`` si aucun token.
    """
    tokens = _TOKEN_RE.findall(raw or "")
    return " OR ".join(f'"{token}"' for token in tokens)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text or "")


def _make_snippet(content: str, query: str) -> str:
    """Extrait centré, en Python pur, sur le premier terme de la requête."""
    lowered = content.lower()
    position = -1
    for token in _tokenize(query):
        index = lowered.find(token.lower())
        if index != -1 and (position == -1 or index < position):
            position = index
    if position == -1:
        start, end = 0, SNIPPET_RADIUS
    else:
        start = max(0, position - SNIPPET_RADIUS // 2)
        end = min(len(content), position + SNIPPET_RADIUS)
    snippet = " ".join(content[start:end].split())
    if start:
        snippet = "…" + snippet
    if end < len(content):
        snippet += "…"
    return snippet


def _citation_ok(lines: Sequence[str], hit: Hit) -> bool:
    """Un extrait est vérifiable s'il apparaît dans les 12 lignes du titre."""
    if not 1 <= hit.line_start <= len(lines):
        return False
    window = " ".join(" ".join(lines[hit.line_start - 1 : hit.line_start + 11]).split())
    probe = hit.snippet.strip("…").strip()
    return bool(probe) and probe in window


def search_vault(
    db_path: Path,
    query: str,
    top: int = 5,
    vault: Path | None = None,
) -> list[Hit]:
    """Interroge FTS5 (``ORDER BY bm25(chunks_fts)``) et construit les hits.

    Si ``vault`` est fourni, chaque citation est revérifiée sur disque ;
    une référence non vérifiée est écartée.
    """
    db_path = Path(db_path)
    if not db_path.exists():
        return []
    fts_query = sanitize_query(query)
    if not fts_query:
        return []
    conn = open_db(db_path)
    try:
        rows = conn.execute(
            "SELECT c.rel_path, c.section_title, c.line_start, c.content, "
            "       bm25(chunks_fts) AS score "
            "FROM chunks_fts f JOIN chunks c ON c.id = f.rowid "
            "WHERE chunks_fts MATCH ? "
            "ORDER BY bm25(chunks_fts) LIMIT ?",
            (fts_query, max(1, int(top))),
        ).fetchall()
    finally:
        conn.close()

    hits = [
        Hit(
            rel_path=row["rel_path"],
            section_title=row["section_title"],
            line_start=row["line_start"],
            snippet=_make_snippet(row["content"], query),
            score=round(row["score"], 4),
        )
        for row in rows
    ]
    if vault is not None:
        hits = _verify(Path(vault), hits)
    return hits


def _verify(vault: Path, hits: Sequence[Hit]) -> list[Hit]:
    cache: dict[str, list[str]] = {}
    verified: list[Hit] = []
    for hit in hits:
        lines = cache.get(hit.rel_path)
        if lines is None:
            try:
                lines = (vault / hit.rel_path).read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
            except OSError:
                lines = []
            cache[hit.rel_path] = lines
        if _citation_ok(lines, hit):
            verified.append(hit)
    return verified
