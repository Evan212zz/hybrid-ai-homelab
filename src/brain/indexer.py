"""Indexeur incrémental : sections Markdown -> SQLite FTS5.

Le coffre Markdown n'est **jamais** écrit : seul le fichier SQLite (``--db``)
est modifié. Un fichier n'est réindexé que si son SHA-256 change ; les
fichiers supprimés ou renommés sur disque sont purgés de SQLite et de FTS5.
"""
from __future__ import annotations

import hashlib
import os
import re
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

#: Répertoires jamais indexés, quelle que soit l'allowlist.
IGNORED_DIRS = frozenset({".obsidian", ".git", ".venv", "node_modules"})

#: Titres Markdown conservés comme bornes de section (``#``, ``##``, ``###``).
_HEADING_RE = re.compile(r"^(#{1,3})[ \t]+(.*?)[ \t]*#*[ \t]*$")

#: Longueur (caractères) maximale d'un chunk : une section de cette taille
#: ou moins reste un chunk unique ; au-delà, découpage par frontières de
#: ligne/mot (jamais en plein mot).
MAX_CHUNK_CHARS = 1200

#: Chevauchement (caractères) visé entre deux sous-chunks consécutifs,
#: lui aussi recalé sur une frontière de mot.
CHUNK_OVERLAP = 150

#: Colonnes indexées de ``chunks_fts``, dans l'ordre exact de la table
#: virtuelle — la pondération ``bm25(...)`` de la recherche suit cet ordre.
FTS_COLUMNS = ("section_title", "content")


@dataclass
class IndexSummary:
    """Résumé chiffré d'une passe d'indexation."""

    indexed: int
    unchanged: int
    removed: int
    chunks_total: int

    def as_dict(self) -> dict:
        return asdict(self)


def sha256_file(path: Path) -> str:
    """Empreinte SHA-256 (hex) du contenu brut d'un fichier."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65_536), b""):
            digest.update(block)
    return digest.hexdigest()


def split_sections(text: str) -> list[dict]:
    """Découpe une page Markdown en sections aux titres ``#``, ``##``, ``###``.

    Retourne des dicts ``{section_title, line_start, content}`` où
    ``line_start`` est le numéro de ligne (1-based) du titre — ou de la
    première ligne pour le préambule. Les blocs de code fence ne découpent
    pas : un ``#`` y restant est traité comme du contenu.
    """
    lines = text.splitlines()
    sections: list[dict] = []
    title, start, buf = "", 1, []
    in_fence = False

    def flush() -> None:
        content = "\n".join(buf).strip()
        if title or content:
            sections.append(
                {"section_title": title, "line_start": start, "content": content}
            )

    for lineno, line in enumerate(lines, start=1):
        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
        match = None if in_fence else _HEADING_RE.match(line)
        if match:
            flush()
            title = match.group(2).strip()
            start = lineno
            buf = [line]
        else:
            buf.append(line)
    flush()
    return sections


#: Motif des frontières de mot (mêmes classes Unicode que la tokenisation
#: FTS5 ``unicode61`` et que la recherche) : espaces, retours à la ligne,
#: ponctuation.
_WORD_BOUNDARY_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _snap_to_word_boundary(text: str, pos: int) -> int:
    """Position ``pos`` recalée sur la frontière de mot la plus proche.

    En plein mot, on revient à la fin du mot précédent (jamais au milieu
    d'un mot) ; en dehors d'un mot, ``pos`` est déjà sur une frontière.
    """
    if not (0 < pos < len(text)):
        return pos
    for match in _WORD_BOUNDARY_RE.finditer(text):
        if match.start() <= pos < match.end():
            return match.start()
        if match.start() > pos:
            break
    return pos


def _split_long_content(content: str) -> list[tuple[int, str]]:
    """Découpe une longue section en sous-chunks aux frontières de ligne/mot.

    Retourne des paires ``(offset, piece)`` où ``offset`` est la position
    réelle du morceau dans ``content``. Chaque sous-chunk vise
    ``MAX_CHUNK_CHARS`` caractères, arrondi à la frontière de ligne la plus
    proche ; si une ligne unique dépasse cette taille, la coupe retombe sur
    une frontière de mot. Le début de chaque sous-chunk (hors premier) est
    recalé ~``CHUNK_OVERLAP`` caractères plus tôt, sur une frontière de
    mot, pour qu'une phrase coupée reste entière d'un côté au moins.
    Déterministe, aucune coupure en plein mot.
    """
    if len(content) <= MAX_CHUNK_CHARS:
        return [(0, content)]
    pieces: list[tuple[int, str]] = []

    def emit(offset: int, text: str) -> None:
        stripped = text.lstrip()
        offset += len(text) - len(stripped)
        if stripped.strip():
            pieces.append((offset, stripped.strip()))

    lines = content.split("\n")
    buf: list[str] = []
    buf_offset = 0
    size = 0
    line_offset = 0
    for line in lines:
        extra = len(line) + (1 if buf else 0)
        if buf and size + extra > MAX_CHUNK_CHARS:
            tail = "\n".join(buf)
            emit(buf_offset, tail)
            keep_from = _snap_to_word_boundary(
                tail, max(0, len(tail) - CHUNK_OVERLAP)
            )
            buf = [tail[keep_from:], line]
            buf_offset = buf_offset + keep_from
            size = len(buf[0]) + 1 + len(line)
        elif len(line) > MAX_CHUNK_CHARS:
            if buf:
                emit(buf_offset, "\n".join(buf))
                buf, size = [], 0
            rest_offset = line_offset
            rest = line
            while len(rest) > MAX_CHUNK_CHARS:
                cut = _snap_to_word_boundary(rest, MAX_CHUNK_CHARS)
                if cut <= 0:  # ligne sans frontière de mot : seule exception
                    cut = MAX_CHUNK_CHARS
                emit(rest_offset, rest[:cut])
                keep_from = _snap_to_word_boundary(
                    rest, max(0, cut - CHUNK_OVERLAP)
                )
                rest_offset += keep_from
                rest = rest[keep_from:]
            buf, buf_offset, size = [rest], rest_offset, len(rest)
        else:
            if not buf:
                buf_offset = line_offset
            buf.append(line)
            size += extra
        line_offset += len(line) + 1
    if buf:
        emit(buf_offset, "\n".join(buf))
    return pieces


def _chunks_for(rel_path: str, sections: Sequence[dict]) -> list[tuple]:
    """Chunks (rel_path, section_title, line_start, content) pour un fichier.

    Les sections de plus de ``MAX_CHUNK_CHARS`` caractères sont découpées
    en sous-chunks aux frontières de ligne/mot (voir
    ``_split_long_content``) ; le ``line_start`` de chaque sous-chunk est
    recalculé à sa position réelle dans le fichier, ce qui garde la
    vérification disque (``search._section_window``) exacte.
    """
    chunks: list[tuple] = []
    for sec in sections:
        content = sec["content"]
        if len(content) <= MAX_CHUNK_CHARS:
            chunks.append((rel_path, sec["section_title"], sec["line_start"], content))
            continue
        for offset, piece in _split_long_content(content):
            line_start = sec["line_start"] + content.count("\n", 0, offset)
            chunks.append((rel_path, sec["section_title"], line_start, piece))
    return chunks


def normalize_rel_path(path: str) -> str:
    """Chemin relatif normalisé : séparateurs ``/``, sans ``./`` ni vide."""
    parts = [p for p in path.replace("\\", "/").split("/") if p not in ("", ".")]
    return "/".join(parts)


def compile_excludes(patterns: Sequence[str] | None) -> list[re.Pattern]:
    """Motifs ``--exclude`` -> regex ancrées sur les chemins normalisés.

    Un motif correspond à un dossier/préfixe ou à un sous-chemin exact :
    ``tests`` exclut ``tests`` et tout son contenu (à la racine ou comme
    sous-chemin), ``examples/demo_vault`` exclut ce sous-chemin où qu'il
    soit, ``*/examples/demo_vault`` impose au moins un dossier parent.
    ``*`` tout entier exclut tout.
    """
    compiled: list[re.Pattern] = []
    for pattern in patterns or ():
        norm = normalize_rel_path(pattern)
        if not norm:
            continue
        if norm == "*":
            body = ".*"
        else:
            body = "/".join(
                "[^/]*" if part == "*" else re.escape(part) for part in norm.split("/")
            )
        compiled.append(re.compile(rf"^(?:.*/)?{body}(?:/.*)?$"))
    return compiled


def iter_markdown_files(vault: Path, allowlist: Sequence[str]) -> list[Path]:
    """Fichiers ``.md`` des sous-dossiers autorisés, ignorés exclus, triés.

    ``allowlist`` : sous-dossiers relatifs au coffre ; ``["."]`` couvre tout
    le coffre. Les dossiers hors coffre ou ignorés (``.obsidian``, ``.git``,
    ``.venv``, ``node_modules``) sont exclus.
    """
    vault = vault.resolve()
    found: set[Path] = set()
    for entry in allowlist:
        root = (vault / entry).resolve()
        if not root.is_dir():
            continue
        if root != vault and not str(root).startswith(str(vault) + os.sep):
            continue  # refuse les évasions type "../autre"
        if root.name in IGNORED_DIRS:
            continue
        for path in root.rglob("*.md"):
            if not path.is_file():
                continue
            if IGNORED_DIRS.intersection(path.relative_to(root).parts[:-1]):
                continue
            found.add(path)
    return sorted(found)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    rel_path TEXT PRIMARY KEY,
    sha256   TEXT NOT NULL,
    size     INTEGER NOT NULL,
    mtime    REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    rel_path      TEXT NOT NULL,
    section_title TEXT NOT NULL,
    line_start    INTEGER NOT NULL,
    content       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_rel ON chunks(rel_path);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    {columns},
    content='chunks',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);
""".format(columns=",\n    ".join(FTS_COLUMNS))


def open_db(db_path: Path) -> sqlite3.Connection:
    """Ouvre (et initialise si besoin) la base SQLite locale."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    return conn


def index_vault(
    vault: Path,
    db_path: Path,
    allowlist: Sequence[str] = (".",),
    exclude: Sequence[str] | None = None,
) -> IndexSummary:
    """Indexe (incrémentalement) les ``.md`` autorisés du coffre dans FTS5.

    - fichiers nouveaux ou SHA-256 différent -> sections réindexées ;
    - fichiers inchangés -> sautés ;
    - fichiers disparus/renommés sur disque -> purgés de ``chunks`` et
      ``chunks_fts`` ;
    - ``exclude`` : motifs de dossiers/sous-chemins (``tests``,
      ``examples/demo_vault``, ``*/examples/demo_vault``) comparés aux
      chemins relatifs normalisés en ``/`` ; une note déjà indexée qui
      correspond à un motif est purgée (comptée dans ``removed``).
    """
    vault = Path(vault).resolve()
    if not vault.is_dir():
        raise FileNotFoundError(f"coffre introuvable : {vault}")
    excluded = compile_excludes(exclude)
    conn = open_db(db_path)
    try:
        known = {row["rel_path"]: row["sha256"] for row in conn.execute(
            "SELECT rel_path, sha256 FROM files"
        )}
        indexed = unchanged = 0
        on_disk: set[str] = set()

        for path in iter_markdown_files(vault, allowlist):
            rel = path.relative_to(vault).as_posix()
            if any(rx.match(rel) for rx in excluded):
                continue  # motif exclu : purgé plus bas via known - on_disk
            on_disk.add(rel)
            digest = sha256_file(path)
            if known.get(rel) == digest:
                unchanged += 1
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            conn.execute("DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE rel_path = ?)", (rel,))
            conn.execute("DELETE FROM chunks WHERE rel_path = ?", (rel,))
            rows = _chunks_for(rel, split_sections(text))
            conn.executemany(
                "INSERT INTO chunks(rel_path, section_title, line_start, content) VALUES (?, ?, ?, ?)",
                rows,
            )
            conn.executemany(
                "INSERT INTO chunks_fts(rowid, section_title, content) VALUES (?, ?, ?)",
                [(row["id"], row["section_title"], row["content"]) for row in conn.execute(
                    "SELECT id, section_title, content FROM chunks WHERE rel_path = ?", (rel,)
                )],
            )
            stat = path.stat()
            conn.execute(
                "INSERT INTO files(rel_path, sha256, size, mtime) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(rel_path) DO UPDATE SET sha256=excluded.sha256, size=excluded.size, mtime=excluded.mtime",
                (rel, digest, stat.st_size, stat.st_mtime),
            )
            indexed += 1

        removed = 0
        for rel in sorted(set(known) - on_disk):
            conn.execute("DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE rel_path = ?)", (rel,))
            conn.execute("DELETE FROM chunks WHERE rel_path = ?", (rel,))
            conn.execute("DELETE FROM files WHERE rel_path = ?", (rel,))
            removed += 1

        conn.commit()
        total = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return IndexSummary(indexed=indexed, unchanged=unchanged, removed=removed, chunks_total=total)
    finally:
        conn.close()
