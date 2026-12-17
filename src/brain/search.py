"""Recherche BM25 sur ``chunks_fts`` et citations déterministes en Python pur.

Les références affichées (``rel_path``, ``section_title``, ``line_start``,
``snippet``, ``score``) sont construites à partir de SQLite puis revérifiées
sur disque : aucun LLM n'invente de lien.

Deux passes de requête : d'abord ``AND`` (tous les termes présents), puis
repli ``OR`` pour compléter si la passe ``AND`` est trop maigre — les
correspondances ``AND`` restent toujours devant les ``OR``. Le score FTS5
est pondéré par colonne (``BM25_WEIGHTS`` : titre ×5, corps ×1) et un bonus/
malus de classement générique (``boost_prefixes`` / ``demote_prefixes``) fait
remonter les notes « vivantes » et descendre les archives, sans jamais les
faire disparaître.
"""
from __future__ import annotations

import math
import re
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from .indexer import open_db

#: Tokens : suites alphanumériques (accents conservés), underscores exclus —
#: mêmes classes que le tokenizer FTS5 ``unicode61`` : ``B2B``, ``F12``,
#: ``Q8``, ``utf8`` ou ``524`` restent des tokens uniques (et ``B_TOKEN``
#: devient ``B`` + ``TOKEN``, comme à l'indexation).
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

#: Bornes de section (mêmes règles que l'indexeur) pour la vérification disque.
_BOUNDARY_RE = re.compile(r"#{1,3}[ \t]+\S")

#: Mots vides français (et quelques anglais) retirés des requêtes longues :
#: ils font match partout dans le coffre et noient le classement BM25.
#: Les termes techniques et les chiffres (``524``, ``RGPD``, ``B2B``,
#: ``SQLite``, ``VRAM``…) ne sont jamais des mots vides.
FR_STOPWORDS = frozenset({
    "a", "ai", "au", "aucun", "aux", "avec", "ce", "cet", "cette", "ces",
    "comment", "dans", "de", "des", "du", "elle", "en", "et", "ete", "eux",
    "il", "je", "la", "le", "les", "leur", "leurs", "lui", "ma", "mais",
    "me", "mes", "mon", "ne", "nos", "notre", "nous", "ont", "on", "ou",
    "où", "par", "pas", "pour", "qu", "que", "quel", "quelle", "quelles",
    "quels", "qui", "sa", "se", "ses", "son", "sur", "ta", "te", "tes",
    "ton", "tu", "un", "une", "vraiment", "vos", "votre", "vous", "y",
    "est", "sont", "être", "avoir", "comme", "aussi", "très", "entre",
    "vers", "chez", "sans", "sous", "donc", "car", "si", "tout", "tous",
    "toute", "toutes", "c", "d", "j", "l", "m", "n", "s", "t",
    # mots « dossier » très fréquents dans les notes d'état (sans accent) :
    "probleme", "regle", "procedure", "eviter", "saturer",
})

#: Préfixes de chemins « faisant autorité » (état courant du coffre) qui
#: reçoivent un bonus de classement — purement génériques, aucun nom de
#: projet privé. ``--boost-prefix`` (CLI) remplace cette liste.
DEFAULT_BOOST_PREFIXES: tuple[str, ...] = ("00-Cockpit/", "compass/", "COCKPIT_LIVE")

#: Préfixes de chemins d'archives / brouillons qui reçoivent un malus —
#: ils restent trouvés s'il n'y a rien de mieux. ``--demote-prefix`` (CLI)
#: remplace cette liste.
DEFAULT_DEMOTE_PREFIXES: tuple[str, ...] = (
    "archives/", "archive/", "NUIT/", "FINALISATION/", "RAPPORT_",
)

#: Bonus/malus (en unités de score BM25, où plus bas = meilleur) appliqués
#: aux chemins boostés/dégradés. Suffisamment fort pour réordonner des
#: candidats proches, pas assez pour enterrer un très bon résultat archivé.
BOOST_BONUS = 1.0
DEMOTE_PENALTY = 1.0

#: Pondération ``bm25(chunks_fts, ...)`` : un poids par colonne de la table
#: virtuelle, dans l'ordre exact de ``indexer.FTS_COLUMNS``
#: (``section_title`` d'abord, ``content`` ensuite). Une correspondance dans
#: le **titre** pèse cinq fois plus que dans le corps : une section qui porte
#: les termes dans son titre remonte nettement devant une section longue qui
#: n'en contient qu'un seul dans son texte.
BM25_WEIGHTS: tuple[float, ...] = (5.0, 1.0)

#: Rayon (caractères) de l'extrait autour du terme le plus rare rencontré.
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


def _quoted(tokens: Sequence[str], joiner: str) -> str:
    """Tokens entre guillemets FTS5, reliés par ``joiner`` (``AND``/``OR``)."""
    return f" {joiner} ".join(f'"{token}"' for token in tokens)


def sanitize_query(raw: str) -> str:
    """Requête FTS5 de repli : tokens entre guillemets reliés par ``OR``.

    Les opérateurs et caractères spéciaux (``--preflight``, ``524``, ``"``,
    ``*``, ``:``…) ne atteignent jamais le moteur en brut. Sur les questions
    en français, les mots vides (``quel``, ``est``, ``la``, ``comment``…)
    sont retirés — ils font match partout et noient le classement BM25 —
    avec repli sur tous les tokens si le filtre ne laisse rien. Retourne
    ``""`` si aucun token.
    """
    return _quoted(_query_tokens(raw), "OR")


def _token_rarity(
    conn: sqlite3.Connection, tokens: Sequence[str]
) -> dict[str, float]:
    """Fréquence documentaire (df, au sens IDF) de chaque token dans le corpus.

    Un token générique (``note``, ``point``…) apparaît dans presque toutes
    les sections : son df est élevé. Les chiffres, sigles et termes
    techniques (``524``, ``RGPD``, ``VRAM``…) ont un df bas. La rareté
    effective dans une section combine ce df et le nombre d'occurrences
    locales, voir ``_make_snippet``.
    """
    rarity: dict[str, float] = {}
    for token in dict.fromkeys(tokens):  # ordre conservé, doublons ignorés
        df = conn.execute(
            "SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH ?",
            (f'"{token}"',),
        ).fetchone()[0]
        rarity[token] = float(max(1, df))
    return rarity


def _snap_outward(content: str, pos: int, forward: bool) -> int:
    """Position ``pos`` recalée sur la frontière de mot la plus proche.

    ``forward=True`` avance jusqu'à la fin du mot englobant (début
    d'extrait), ``forward=False`` recule jusqu'au début du mot englobant
    (fin d'extrait). En dehors d'un mot, ``pos`` est déjà sur une
    frontière et reste inchangée.
    """
    if not (0 < pos < len(content)):
        return pos
    for match in _TOKEN_RE.finditer(content):
        if match.start() < pos < match.end():  # en plein mot : on recale
            return match.end() if forward else match.start()
        if match.start() >= pos:  # déjà sur une frontière
            break
    return pos


def _make_snippet(
    content: str, tokens: Sequence[str], rarity: dict[str, float] | None = None
) -> str:
    """Extrait centré, en Python pur, sur le terme le plus rare présent.

    Le terme retenu est le plus rare : fréquence documentaire corpus
    (``_token_rarity``) multipliée par le nombre d'occurrences locales dans
    la section, au dénominateur. Un terme générique comme ``note``
    (partout, répété) ne déplace donc plus l'extrait ; un terme technique
    rare centre l'extrait sur le passage utile. À rareté égale, le terme
    le plus long gagne.
    """
    lowered = content.lower()
    best_position, best_key = -1, (math.inf, 0)
    for token in tokens:
        needle = token.lower()
        # Ancrage sur frontière de mot (mêmes classes Unicode que le
        # tokenizer FTS5) : « B2B » n'ancre plus dans « abb2bcd », ni
        # l'ancrage du snippet au milieu d'un mot.
        positions: list[int] = []
        for match in re.finditer(
            rf"[^\W_]*{re.escape(needle)}[^\W_]*", lowered
        ):
            if match.group(0) == needle:
                positions.append(match.start())
        if not positions:
            continue
        df = 1.0 if rarity is None else rarity.get(token, 1.0)
        score = 1.0 / (df * len(positions))
        key = (-score, -len(token))
        if key < best_key:
            best_position, best_key = positions[0], key
    if best_position == -1:
        start, end = 0, SNIPPET_RADIUS
    else:
        start = max(0, best_position - SNIPPET_RADIUS // 2)
        end = min(len(content), best_position + SNIPPET_RADIUS)
        # Recalage sur frontière de mot : ni le début ni la fin de
        # l'extrait ne coupent un mot en deux.
        start = _snap_outward(content, start, forward=True)
        end = _snap_outward(content, end, forward=False)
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


def _match_prefix(rel_path: str, prefixes: Sequence[str]) -> bool:
    """Le chemin relatif contient l'un des préfixes (à la racine ou en
    sous-chemin, insensible à la casse)."""
    lowered = rel_path.lower()
    return any(prefix.lower() in lowered for prefix in prefixes if prefix)


def _weighted_score(
    rel_path: str,
    bm25: float,
    boost_prefixes: Sequence[str],
    demote_prefixes: Sequence[str],
) -> float:
    """Score de classement : BM25 (plus bas = meilleur) + bonus/malus."""
    score = bm25
    if _match_prefix(rel_path, boost_prefixes):
        score -= BOOST_BONUS
    if _match_prefix(rel_path, demote_prefixes):
        score += DEMOTE_PENALTY
    return score


def _live_filter_sql(
    prefixes: Sequence[str],
) -> tuple[str, list[str]]:
    """Clause ``AND`` SQL filtrant ``c.rel_path`` sur les préfixes boostés.

    Utilisée quand ``live_only=True`` : le filtre s'applique **avant**
    ``ORDER BY bm25(...) LIMIT ?`` — des chunks hors liste ne peuvent donc
    plus saturer ``limit`` et évincer les notes vivantes. Sémantique
    identique à ``_match_prefix`` (sous-chemin, insensible à la casse),
    en requête paramétrée.
    """
    usable = [prefix for prefix in prefixes if prefix]
    if not usable:
        return "", []
    clauses = " OR ".join(
        r"lower(c.rel_path) LIKE ? ESCAPE '\'" for _ in usable
    )
    params = [
        "%"
        + prefix.lower()
        .replace("\\", "\\\\")
        .replace("%", "\\%")
        .replace("_", "\\_")
        + "%"
        for prefix in usable
    ]
    return f" AND ({clauses})", params


def _fts_rows(
    conn: sqlite3.Connection,
    fts_query: str,
    limit: int,
    live_prefixes: Sequence[str] | None = None,
) -> list[sqlite3.Row]:
    """Une passe FTS5 triée par score BM25 croissant (meilleur d'abord).

    En FTS5, ``bm25()`` renvoie un score **négatif** : plus il est bas
    (négatif), plus le document est pertinent — d'où ``ORDER BY`` croissant.
    La pondération ``BM25_WEIGHTS`` suit l'ordre exact des colonnes de
    ``chunks_fts`` (``section_title`` 5.0, ``content`` 1.0) : une section
    dont le **titre** porte les termes bat une section longue qui n'en
    contient qu'un seul dans son corps.

    ``live_prefixes`` : si fourni (``live_only``), les chemins correspondant
    à ces préfixes sont filtrés en SQL (``WHERE`` paramétré sur
    ``c.rel_path``) avant le tri et le ``LIMIT``.
    """
    weights = ", ".join(f"{weight}" for weight in BM25_WEIGHTS)
    live_sql, live_params = (
        _live_filter_sql(live_prefixes) if live_prefixes is not None else ("", [])
    )
    return conn.execute(
        "SELECT c.rel_path, c.section_title, c.line_start, c.content, "
        f"       bm25(chunks_fts{', ' if weights else ''}{weights}) AS score "
        "FROM chunks_fts f JOIN chunks c ON c.id = f.rowid "
        f"WHERE chunks_fts MATCH ?{live_sql} "
        f"ORDER BY bm25(chunks_fts{', ' if weights else ''}{weights}) LIMIT ?",
        (fts_query, *live_params, limit),
    ).fetchall()


def search_vault(
    db_path: Path,
    query: str,
    top: int = 5,
    vault: Path | None = None,
    boost_prefixes: Sequence[str] | None = None,
    demote_prefixes: Sequence[str] | None = None,
    live_only: bool = False,
) -> list[Hit]:
    """Recherche FTS5 en deux passes, ``AND`` prioritaire puis repli ``OR``.

    - passe 1 : ``"t1" AND "t2"`` — si elle remplit déjà ``top`` slots
      dédupliqués, la passe ``OR`` n'est pas lancée ;
    - passe 2 : ``"t1" OR "t2"`` complète seulement si la passe 1 est trop
      maigre, sans jamais dupliquer un ``(rel_path, section_title)`` déjà
      retenu — les hits ``AND`` restent donc devant les hits ``OR`` ;
    - candidats sur-récupérés (``max(top * 5, 25)``) puis dédupliqués par
      ``(rel_path, section_title)``, meilleur score conservé ;
    - ``boost_prefixes`` / ``demote_prefixes`` : bonus/malus de classement
      sur les chemins relatifs (listes génériques par défaut, voir
      ``DEFAULT_BOOST_PREFIXES`` / ``DEFAULT_DEMOTE_PREFIXES``) ;
    - ``live_only`` : ne conserve que les chemins correspondant aux préfixes
      boostés (questions d'état courant) ; le filtre est appliqué en SQL
      (``WHERE`` paramétré sur ``c.rel_path``) avant ``ORDER BY`` et
      ``LIMIT`` — des chunks mieux classés mais hors liste ne peuvent plus
      saturer le bassin de candidats ;
    - si ``vault`` est fourni, chaque citation est revérifiée sur disque ;
      une référence non vérifiée est écartée.
    """
    db_path = Path(db_path)
    if not db_path.exists():
        return []
    tokens = _query_tokens(query)
    if not tokens:
        return []
    boost = tuple(boost_prefixes) if boost_prefixes is not None else DEFAULT_BOOST_PREFIXES
    demote = (
        tuple(demote_prefixes) if demote_prefixes is not None else DEFAULT_DEMOTE_PREFIXES
    )
    limit = max(max(1, int(top)) * 5, 25)
    top_n = max(1, int(top))
    best: dict[tuple[str, str], tuple[int, float, Hit]] = {}

    def absorb(rows: Sequence[sqlite3.Row], pass_index: int) -> None:
        for row in rows:  # rows déjà triées par score croissant (meilleur d'abord)
            key = (row["rel_path"], row["section_title"])
            if key in best:
                continue  # passe AND prioritaire : jamais écrasée par OR
            best[key] = (
                pass_index,
                _weighted_score(row["rel_path"], row["score"], boost, demote),
                Hit(
                    rel_path=row["rel_path"],
                    section_title=row["section_title"],
                    line_start=row["line_start"],
                    snippet=_make_snippet(row["content"], tokens, rarity),
                    score=round(row["score"], 4),
                ),
            )

    conn = open_db(db_path)
    try:
        rarity = _token_rarity(conn, tokens)
        # live_only : le filtre SQL s'applique avant ORDER BY/LIMIT — les
        # notes vivantes ne peuvent plus être évincées du bassin de
        # candidats par des chunks mieux classés mais hors liste.
        live = boost if live_only else None
        absorb(_fts_rows(conn, _quoted(tokens, "AND"), limit, live), 0)
        if len(best) < top_n or live_only:
            # Repli OR : complète seulement si AND est trop maigre (ou si
            # live_only a besoin d'élargir le bassin de candidats).
            absorb(_fts_rows(conn, _quoted(tokens, "OR"), limit, live), 1)
    finally:
        conn.close()

    # Les hits AND (passe 0) restent toujours devant les hits OR (passe 1) ;
    # à l'intérieur de chaque passe, le score pondéré classe les candidats.
    ranked = sorted(best.values(), key=lambda entry: (entry[0], entry[1]))
    if live_only:
        ranked = [
            entry for entry in ranked if _match_prefix(entry[2].rel_path, boost)
        ]
    hits = [hit for _, _, hit in ranked[:top_n]]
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
