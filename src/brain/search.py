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

#: Bornes de section (mêmes règles que l'indexeur) pour la vérification disque.
_BOUNDARY_RE = re.compile(r"#{1,3}[ \t]+\S")

#: Mots vides français (et quelques anglais) retirés des requêtes longues :
#: ils font match partout dans le coffre et noient le classement BM25.
FR_STOPWORDS = frozenset({
    "a", "au", "aucun", "aux", "avec", "ce", "cet", "cette", "ces",
    "dans", "de", "des", "du", "elle", "en", "et", "eux", "il", "je", "la",
    "le", "les", "leur", "leurs", "lui", "ma", "mais", "me", "mes", "mon",
    "ne", "nos", "notre", "nous", "on", "ou", "où", "par", "pas", "pour",
    "qu", "que", "quel", "quelle", "quelles", "quels", "qui", "sa", "se",
    "ses", "son", "sur", "ta", "te", "tes", "ton", "tu", "un", "une",
    "vos", "votre", "vous", "y", "est", "sont", "être", "avoir", "comme",
    "aussi", "très", "entre", "vers", "chez", "sans", "sous", "donc",
    "car", "si", "tout", "tous", "toute", "toutes", "c", "d", "j", "l", "n", "s", "t",
})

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


def _query_tokens(raw: str) -> list[str]:
    """Tokens utiles d'une requête : mots vides retirés, repli si vide."""
    tokens = _TOKEN_RE.findall(raw or "")
    kept = [token for token in tokens if token.lower() not in FR_STOPWORDS]
    return kept or tokens


def sanitize_query(raw: str) -> str:
    """Transforme n'importe quelle saisie en requête FTS5 valide.

    Les opérateurs et caractères spéciaux (``--preflight``, ``524``, ``"``,
    ``*``, ``:``…) ne atteignent jamais le moteur en brut : seuls des tokens
    entre guillemets, reliés par ``OR``. Sur les questions en français, les
    mots vides (``quel``, ``est``, ``la``…) sont retirés — ils font match
    partout et noient le classement BM25 — avec repli sur tous les tokens
    si le filtre ne laisse rien. Retourne ``""`` si aucun token.
    """
    return " OR ".join(f'"{token}"' for token in _query_tokens(raw))


def _make_snippet(content: str, tokens: Sequence[str]) -> str:
    """Extrait centré, en Python pur, sur le premier terme utile rencontré."""
    lowered = content.lower()
    position = -1
    for token in tokens:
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
    """Un extrait est vérifiable s'il apparaît dans le texte de sa section.

    La fenêtre de vérification va du titre (``line_start``) jusqu'au titre
    suivant — mêmes bornes que le découpage de l'indexeur, fences comprises —
    et non plus 12 lignes seulement : les chunks d'une longue section
    commencent après la 12ᵉ ligne et étaient écartés à tort.
    """
    if not 1 <= hit.line_start <= len(lines):
        return False
    window = _section_window(lines, hit.line_start)
    probe = hit.snippet.strip("…").strip()
    return bool(probe) and probe in window


def _section_window(lines: Sequence[str], start: int) -> str:
    """Texte normalisé d'une section : du titre jusqu'au titre suivant."""
    buf: list[str] = []
    in_fence = False
    for index, line in enumerate(lines, start=1):
        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
        if index < start:
            continue
        if index > start and not in_fence and _BOUNDARY_RE.match(line):
            break
        buf.append(line)
    return " ".join(" ".join(buf).split())


def search_vault(
    db_path: Path,
    query: str,
    top: int = 5,
    vault: Path | None = None,
) -> list[Hit]:
    """Interroge FTS5 (``ORDER BY bm25(chunks_fts)``) et construit les hits.

    Les candidats SQL sont sur-récupérés (``max(top * 5, 25)``) puis
    dédupliqués par ``(rel_path, section_title)`` — meilleur score BM25
    conservé — avant la troncature à ``top`` : sans cela, les fenêtres d'une
    même longue section monopolisaient tous les slots.

    Si ``vault`` est fourni, chaque citation est revérifiée sur disque ;
    une référence non vérifiée est écartée.
    """
    db_path = Path(db_path)
    if not db_path.exists():
        return []
    fts_query = sanitize_query(query)
    if not fts_query:
        return []
    tokens = _query_tokens(query)
    conn = open_db(db_path)
    try:
        rows = conn.execute(
            "SELECT c.rel_path, c.section_title, c.line_start, c.content, "
            "       bm25(chunks_fts) AS score "
            "FROM chunks_fts f JOIN chunks c ON c.id = f.rowid "
            "WHERE chunks_fts MATCH ? "
            "ORDER BY bm25(chunks_fts) LIMIT ?",
            (fts_query, max(max(1, int(top)) * 5, 25)),
        ).fetchall()
    finally:
        conn.close()

    best: dict[tuple[str, str], Hit] = {}
    for row in rows:  # rows déjà triées par score croissant (meilleur d'abord)
        key = (row["rel_path"], row["section_title"])
        if key in best:
            continue
        best[key] = Hit(
            rel_path=row["rel_path"],
            section_title=row["section_title"],
            line_start=row["line_start"],
            snippet=_make_snippet(row["content"], tokens),
            score=round(row["score"], 4),
        )
    hits = sorted(best.values(), key=lambda hit: hit.score)[: max(1, int(top))]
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
