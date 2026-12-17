"""Tests unitaires du moteur de mémoire locale ``brain``.

Couverture : indexation incrémentale SHA-256, suppression/renommage de
fichiers, allowlist stricte, BM25 sur caractères spéciaux, pondération par
colonne (titre ×5 vs corps ×1), recherche en 2 passes (AND prioritaire,
repli OR), pondération boost/demote, --live-only filtré en SQL avant LIMIT,
extraits centrés sur le terme le plus rare, tokenisation alignée sur FTS5
unicode61 (termes alphanumériques ``B2B``/``F12``), découpage en chunks et
extraits jamais coupés en plein mot, AND sur termes éloignés (> 300 car.),
sections indexées en fin de très longs fichiers (> 1 700 lignes), repli
propre quand Ollama est hors ligne (HTTP bouchonné), benchmark ``eval``
(>= 8/10).
"""
from __future__ import annotations

import json
import sqlite3
import sys
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from brain.cli import OLLAMA_FALLBACK, ask_ollama, main  # noqa: E402
from brain.indexer import (  # noqa: E402
    MAX_CHUNK_CHARS,
    index_vault,
    sha256_file,
    split_sections,
)
from brain.search import (  # noqa: E402
    BM25_WEIGHTS,
    DEFAULT_BOOST_PREFIXES,
    DEFAULT_DEMOTE_PREFIXES,
    FR_STOPWORDS,
    _TOKEN_RE,
    _make_snippet,
    _query_tokens,
    sanitize_query,
    search_vault,
)

DEMO_VAULT = ROOT / "examples" / "demo_vault"
EVAL_QUESTIONS = ROOT / "examples" / "eval_questions.json"


def write_note(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def indexed_paths(db_path: Path) -> set[str]:
    conn = sqlite3.connect(db_path)
    try:
        return {row[0] for row in conn.execute("SELECT rel_path FROM files")}
    finally:
        conn.close()


# --------------------------------------------------------------------------
# Découpage en sections
# --------------------------------------------------------------------------

def test_split_sections_line_numbers_and_titles() -> None:
    text = (
        "Préambule du document.\n"
        "\n"
        "# Titre un\n"
        "Contenu un.\n"
        "## Titre deux\n"
        "Contenu deux.\n"
        "#### pas une borne\n"
        "Reste dans la section deux.\n"
    )
    sections = split_sections(text)
    assert [s["section_title"] for s in sections] == ["", "Titre un", "Titre deux"]
    assert [s["line_start"] for s in sections] == [1, 3, 5]
    assert "Reste dans la section deux." in sections[-1]["content"]
    assert "#### pas une borne" in sections[-1]["content"]


def test_split_sections_ignores_headings_inside_code_fences() -> None:
    text = "# Vrai titre\n```powershell\n# commentaire powershell\n```\nfin\n"
    sections = split_sections(text)
    assert len(sections) == 1
    assert sections[0]["section_title"] == "Vrai titre"


# --------------------------------------------------------------------------
# Indexation incrémentale SHA-256
# --------------------------------------------------------------------------

def test_sha256_file_is_content_hash(tmp_path: Path) -> None:
    note = write_note(tmp_path / "note.md", "# A\ncontenu\n")
    digest = sha256_file(note)
    assert len(digest) == 64
    assert digest == sha256_file(note)
    note.write_text("# A\ncontenu modifié\n", encoding="utf-8")
    assert sha256_file(note) != digest


def test_incremental_index_skips_unchanged_and_reindexes_modified(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    write_note(vault / "a.md", "# Alpha\npremier contenu\n")
    write_note(vault / "b.md", "# Beta\nsecond contenu\n")
    db = tmp_path / "brain.db"

    first = index_vault(vault, db, ["."])
    assert (first.indexed, first.unchanged, first.removed) == (2, 0, 0)
    assert first.chunks_total >= 2

    second = index_vault(vault, db, ["."])
    assert (second.indexed, second.unchanged, second.removed) == (0, 2, 0)

    write_note(vault / "a.md", "# Alpha\ncontenu changé\n")
    third = index_vault(vault, db, ["."])
    assert (third.indexed, third.unchanged, third.removed) == (1, 1, 0)

    hits = search_vault(db, "changé", top=5, vault=vault)
    assert [h.rel_path for h in hits] == ["a.md"]
    assert hits[0].section_title == "Alpha"
    assert hits[0].line_start == 1


# --------------------------------------------------------------------------
# Suppression et renommage sur disque
# --------------------------------------------------------------------------

def test_deleted_file_is_purged_from_sqlite_and_fts(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    write_note(vault / "garde.md", "# Garde\ncontenu conservé\n")
    write_note(vault / "supprime.md", "# Fantôme\ncontenu disparu\n")
    db = tmp_path / "brain.db"

    index_vault(vault, db, ["."])
    assert search_vault(db, "disparu", vault=vault)

    (vault / "supprime.md").unlink()
    summary = index_vault(vault, db, ["."])
    assert summary.removed == 1
    assert "supprime.md" not in indexed_paths(db)
    assert search_vault(db, "disparu", vault=vault) == []
    conn = sqlite3.connect(db)
    try:
        assert conn.execute("SELECT COUNT(*) FROM chunks WHERE rel_path='supprime.md'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH '\"disparu\"'").fetchone()[0] == 0
    finally:
        conn.close()


def test_renamed_file_is_purged_then_reindexed(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    old = write_note(vault / "ancien.md", "# Section\ncontenu qui déménage\n")
    db = tmp_path / "brain.db"

    index_vault(vault, db, ["."])
    old.rename(vault / "nouveau.md")
    summary = index_vault(vault, db, ["."])
    assert summary.removed == 1
    assert summary.indexed == 1
    assert indexed_paths(db) == {"nouveau.md"}

    hits = search_vault(db, "déménage", vault=vault)
    assert [h.rel_path for h in hits] == ["nouveau.md"]


# --------------------------------------------------------------------------
# Allowlist stricte
# --------------------------------------------------------------------------

def test_allowlist_is_strict_and_ignores_internal_dirs(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    write_note(vault / "00-Cockpit" / "note.md", "# Cockpit\ncontenu autorisé\n")
    write_note(vault / "09-Interdit" / "note.md", "# Interdit\ncontenu exclu\n")
    write_note(vault / ".obsidian" / "cache.md", "# Cache\ncontenu interne\n")
    write_note(vault / ".git" / "hook.md", "# Hook\ncontenu git\n")
    write_note(vault / ".venv" / "lib.md", "# Lib\ncontenu venv\n")
    write_note(vault / "node_modules" / "paquet.md", "# Paquet\ncontenu npm\n")
    db = tmp_path / "brain.db"

    index_vault(vault, db, ["00-Cockpit"])
    assert indexed_paths(db) == {"00-Cockpit/note.md"}
    assert search_vault(db, "exclu", vault=vault) == []
    assert search_vault(db, "interne", vault=vault) == []

    # Rétrécir l'allowlist ne supprime pas ce qui est toujours sur disque,
    # mais élargir indexe bien le nouveau dossier.
    summary = index_vault(vault, db, ["00-Cockpit", "09-Interdit"])
    assert summary.indexed == 1
    assert "09-Interdit/note.md" in indexed_paths(db)
    assert search_vault(db, "contenu", vault=vault)


# --------------------------------------------------------------------------
# Exclusion (--exclude) : saut à l'indexation + purge des entrées existantes
# --------------------------------------------------------------------------

def test_exclude_skips_matching_paths(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    write_note(vault / "01-Projets" / "note.md", "# Note\ncontenu projet\n")
    write_note(vault / "examples" / "demo_vault" / "x.md", "# X\ncontenu exemple\n")
    write_note(vault / "tests" / "t.md", "# T\ncontenu test\n")
    write_note(vault / "profond" / "a" / "b" / "c.md", "# C\ncontenu profond\n")
    write_note(vault / "a" / "b" / "d.md", "# D\ncontenu racine\n")
    db = tmp_path / "brain.db"

    index_vault(vault, db, ["."], exclude=["tests", "examples/demo_vault", "*/a/b"])
    # `*/a/b` impose un dossier parent : a/b à la racine survit.
    assert indexed_paths(db) == {"01-Projets/note.md", "a/b/d.md"}
    assert search_vault(db, "exemple", vault=vault) == []
    assert search_vault(db, "profond", vault=vault) == []


def test_exclude_purges_previously_indexed_notes(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    write_note(vault / "01-Projets" / "note.md", "# Note\ncontenu projet\n")
    write_note(vault / "examples" / "demo_vault" / "x.md", "# X\ncontenu exemple\n")
    db = tmp_path / "brain.db"

    first = index_vault(vault, db, ["."])
    assert first.indexed == 2
    assert search_vault(db, "exemple", vault=vault)

    second = index_vault(vault, db, ["."], exclude=["examples/demo_vault"])
    assert (second.indexed, second.unchanged, second.removed) == (0, 1, 1)
    assert indexed_paths(db) == {"01-Projets/note.md"}
    assert search_vault(db, "exemple", vault=vault) == []
    conn = sqlite3.connect(db)
    try:
        assert conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE rel_path='examples/demo_vault/x.md'"
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH '\"exemple\"'"
        ).fetchone()[0] == 0
    finally:
        conn.close()


def test_index_cli_accepts_exclude(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    vault = tmp_path / "vault"
    write_note(vault / "01-Projets" / "note.md", "# Note\ncontenu projet\n")
    write_note(vault / "tests" / "t.md", "# T\ncontenu test\n")
    db = tmp_path / "brain.db"

    main(["index", "--vault", str(vault), "--db", str(db)])
    assert indexed_paths(db) == {"01-Projets/note.md", "tests/t.md"}

    code = main(
        ["index", "--vault", str(vault), "--db", str(db), "--exclude", "tests"]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "removed=1" in out
    assert indexed_paths(db) == {"01-Projets/note.md"}


# --------------------------------------------------------------------------
# BM25 : requêtes avec caractères spéciaux
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("--preflight", '"preflight"'),
        ("524", '"524"'),
        ('que faire avec "guillemets" et * ? (parenthèses) ^:', '"faire" OR "guillemets" OR "parenthèses"'),  # mots vides retirés
        ("!!! ???", ""),
        ("c'est la", '"c" OR "est" OR "la"'),  # repli : tous les tokens si le filtre vide
        (
            "comment eviter le probleme 524",
            '"524"',
        ),  # mots vides elargis, chiffres intacts
    ],
)
def test_sanitize_query_never_breaks_fts_syntax(raw: str, expected: str) -> None:
    assert sanitize_query(raw) == expected


def test_search_special_chars_returns_hits_without_error(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    write_note(vault / "pipeline.md", "# Preflight\nla campagne démarre avec --preflight puis court\n")
    write_note(vault / "reseau.md", "# Codes HTTP\nle passerelle renvoie 524 sur timeout\n")
    db = tmp_path / "brain.db"
    index_vault(vault, db, ["."])

    hits = search_vault(db, "--preflight", top=5, vault=vault)
    assert [h.rel_path for h in hits] == ["pipeline.md"]

    hits = search_vault(db, "524", top=5, vault=vault)
    assert [h.rel_path for h in hits] == ["reseau.md"]

    # Une requête entièrement non verbeuse ne lève jamais d'erreur FTS5.
    assert search_vault(db, "!!! ???", vault=vault) == []


def test_search_citations_are_exact_and_verified(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    write_note(
        vault / "note.md",
        "# Titre\n## Sous-section\nle mot-clé introuvable ailleurs apparaît ici\n",
    )
    db = tmp_path / "brain.db"
    index_vault(vault, db, ["."])

    hits = search_vault(db, "introuvable", top=5, vault=vault)
    assert len(hits) == 1
    hit = hits[0]
    assert hit.rel_path == "note.md"
    assert hit.section_title == "Sous-section"
    assert hit.line_start == 2
    lines = (vault / "note.md").read_text(encoding="utf-8").splitlines()
    assert lines[hit.line_start - 1].strip() == "## Sous-section"
    assert "introuvable" in hit.snippet
    assert hit.score == pytest.approx(hit.score)  # score numérique défini

    # Base inexistante : pas d'erreur, aucun résultat.
    assert search_vault(tmp_path / "absent.db", "introuvable", vault=vault) == []


# --------------------------------------------------------------------------
# Déduplication (rel_path, section_title) + questions longues en français
# --------------------------------------------------------------------------

def test_search_deduplicates_by_path_and_section(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    lignes = "\n".join(f"alpha alpha ligne {i} " + "x" * 110 for i in range(6))
    write_note(vault / "longue.md", f"# Longue section\n{lignes}\n")
    write_note(vault / "courte.md", "# Autre section\n" + "y " * 140 + "alpha\n")
    db = tmp_path / "brain.db"
    index_vault(vault, db, ["."])

    # Sans déduplication, les deux slots seraient deux fenêtres de la même
    # section de longue.md ; ici chaque (rel_path, section_title) apparaît une
    # fois, avec le meilleur score BM25 conservé.
    hits = search_vault(db, "alpha", top=2, vault=vault)
    assert len(hits) == 2
    keys = {(h.rel_path, h.section_title) for h in hits}
    assert len(keys) == 2
    assert {h.rel_path for h in hits} == {"longue.md", "courte.md"}
    assert hits[0].rel_path == "longue.md"


def test_long_french_question_returns_relevant_excerpts(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    corps = "\n".join(f"point de contexte numéro {i}" for i in range(1, 15))
    write_note(
        vault / "00-Cockpit" / "focus.md",
        "# Focus de la semaine\n" + corps + "\n"
        "Le focus actif du cockpit : stage BTS SIO, WIP = 1.\n"
        "Rien d'autre ne passe avant la revue de vendredi matin.\n",
    )
    write_note(
        vault / "01-Projets" / "stage.md",
        "# Candidature stage\n"
        "Prochaine action : envoyer la candidature au tuteur.\n",
    )
    write_note(
        vault / "02-BTS-SIO" / "reseau.md",
        "# Codes HTTP\nle passerelle renvoie 524 sur timeout\n",
    )
    write_note(
        vault / "01-Projets" / "pipeline.md",
        "# Preflight\nla campagne démarre avec --preflight puis court\n",
    )
    db = tmp_path / "brain.db"
    index_vault(vault, db, ["."])

    hits = search_vault(
        db,
        "Quel est mon focus actif et quelle est la prochaine action ?",
        top=5,
        vault=vault,
    )
    # Les mots vides sont retirés et la longue section reste vérifiable sur
    # disque : plusieurs extraits pertinents, pas un seul.
    assert len(hits) >= 2
    assert {"00-Cockpit/focus.md", "01-Projets/stage.md"} <= {
        h.rel_path for h in hits
    }
    extraits = " ".join(h.snippet.lower() for h in hits)
    assert "focus actif" in extraits
    assert "prochaine action" in extraits

    # Pas de régression sur les termes techniques exacts.
    assert [h.rel_path for h in search_vault(db, "524", top=5, vault=vault)] == [
        "02-BTS-SIO/reseau.md"
    ]
    assert [
        h.rel_path for h in search_vault(db, "--preflight", top=5, vault=vault)
    ] == ["01-Projets/pipeline.md"]


def test_ask_cli_long_french_question_prints_several_excerpts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise urllib.error.URLError("ollama hors ligne")

    monkeypatch.setattr("urllib.request.urlopen", refuse)
    vault = tmp_path / "vault"
    corps = "\n".join(f"point de contexte numéro {i}" for i in range(1, 15))
    write_note(
        vault / "focus.md",
        "# Focus de la semaine\n" + corps + "\n"
        "Le focus actif est le stage ; la prochaine action est dater la candidature.\n"
        "Rien d'autre ne passe avant la revue de vendredi matin.\n",
    )
    write_note(
        vault / "stage.md",
        "# Candidature stage\nProchaine action : envoyer la candidature au tuteur.\n",
    )
    db = tmp_path / "brain.db"
    index_vault(vault, db, ["."])

    code = main(
        [
            "ask",
            "Quel est mon focus actif et quelle est la prochaine action ?",
            "--vault",
            str(vault),
            "--db",
            str(db),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert OLLAMA_FALLBACK in out
    assert "focus.md >" in out and "stage.md >" in out


# --------------------------------------------------------------------------
# Recherche en 2 passes : AND prioritaire, repli OR
# --------------------------------------------------------------------------

def test_two_pass_and_hits_before_or_hits(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    write_note(
        vault / "deux-termes.md",
        "# Les deux\nle terme alpha et le terme beta figurent ici ensemble\n",
    )
    write_note(
        vault / "un-terme.md",
        "# Un seul\n" + "alpha " * 40 + "et rien d'autre qui aide\n",
    )
    db = tmp_path / "brain.db"
    index_vault(vault, db, ["."])

    # La passe AND (les deux termes) passe devant la passe OR, meme si le
    # candidat OR est bien plus dense en « alpha » (meilleur BM25 brut).
    hits = search_vault(db, "alpha beta", top=2, vault=vault)
    assert [h.rel_path for h in hits] == ["deux-termes.md", "un-terme.md"]

    # Passe AND seule quand elle suffit a remplir top.
    hits = search_vault(db, "alpha beta", top=1, vault=vault)
    assert [h.rel_path for h in hits] == ["deux-termes.md"]


# --------------------------------------------------------------------------
# Pondération BM25 par colonne : le titre porte les termes
# --------------------------------------------------------------------------

def test_bm25_weights_match_fts_column_order() -> None:
    """Un poids par colonne de ``chunks_fts``, dans l'ordre exact de la table."""
    from brain.indexer import FTS_COLUMNS

    assert FTS_COLUMNS == ("section_title", "content")
    assert len(BM25_WEIGHTS) == len(FTS_COLUMNS)
    # section_title doit être nettement plus lourd que content.
    assert BM25_WEIGHTS[0] >= 3 * BM25_WEIGHTS[1]


def test_title_match_beats_isolated_body_occurrence(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    write_note(
        vault / "titre-exact.md",
        "# Plan de sauvegarde differentiel\n"
        "le plan est relu chaque lundi matin\n",
    )
    write_note(
        vault / "corps-long.md",
        "# Sauvegarde\n"
        + "plan de sauvegarde regulier " * 20
        + "le rapport differentiel differentiel differentiel differentiel est cite ici\n"
        + "plan de sauvegarde regulier " * 20
        + "fin du bloc dense\n",
    )
    db = tmp_path / "brain.db"
    index_vault(vault, db, ["."])

    # SANS ponderation, la section longue gagne au BM25 brut (corps sature
    # en « plan »/« sauvegarde », « differentiel » repete en corps, titre
    # hors sujet) : c'est le mauvais reflexe que la ponderation titre x5
    # doit corriger.
    conn = sqlite3.connect(db)
    try:
        plain = conn.execute(
            "SELECT c.rel_path FROM chunks_fts f JOIN chunks c ON c.id = f.rowid "
            "WHERE chunks_fts MATCH '\"plan\" AND \"sauvegarde\" AND \"differentiel\"' "
            "ORDER BY bm25(chunks_fts)"
        ).fetchall()
        # Scores BM25 ponderes bruts (avant l'arrondi d'affichage de Hit) :
        # avec le decoupage 1200 car. par frontieres, les scores arrondis
        # peuvent converger vers -0.0 ; le classement exact se lit ici.
        weighted = conn.execute(
            "SELECT c.rel_path, bm25(chunks_fts, 5.0, 1.0) AS s "
            "FROM chunks_fts f JOIN chunks c ON c.id = f.rowid "
            "WHERE chunks_fts MATCH '\"plan\" AND \"sauvegarde\" AND \"differentiel\"' "
            "ORDER BY s"
        ).fetchall()
    finally:
        conn.close()
    assert plain[0][0] == "corps-long.md"  # meilleur candidat brut = le corps dense
    assert weighted[0][0] == "titre-exact.md"  # ponderation titre x5 : meilleur score brut
    assert weighted[0][1] < weighted[1][1]

    # AVEC ponderation (titre x5), la section dont le titre porte les termes
    # remonte nettement devant la section longue ou seuls le corps et la
    # sous-section « Sauvegarde » contiennent les mots.
    hits = search_vault(db, "plan sauvegarde differentiel", top=2, vault=vault)
    assert [h.rel_path for h in hits] == ["titre-exact.md", "corps-long.md"]
    assert hits[0].score <= hits[1].score  # score BM25 plus bas = meilleur
    assert hits[0].section_title == "Plan de sauvegarde differentiel"


# --------------------------------------------------------------------------
# Pondération d'autorité : boost / demote (options CLI homonymes)
# --------------------------------------------------------------------------

def test_boost_and_demote_prefixes_reorder_without_hiding(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    write_note(
        vault / "archives/ancienne.md",
        "# Note\nle mot cle important revient important deux fois ici, sous la poussiere\n",
    )
    write_note(
        vault / "compass/active.md",
        "# Note\nle mot cle important n apparait qu une seule fois ici\n",
    )
    db = tmp_path / "brain.db"
    index_vault(vault, db, ["."])

    # Sans pondération (listes vides -> pas de defauts), l'archive gagne au
    # BM25 brut (terme plus dense).
    plain = search_vault(
        db, "important", top=2, vault=vault, boost_prefixes=[], demote_prefixes=[]
    )
    assert [h.rel_path for h in plain] == [
        "archives/ancienne.md",
        "compass/active.md",
    ]

    # boost + malus : le chemin vivant passe devant l'archive, qui reste
    # presente juste derriere.
    hits = search_vault(
        db,
        "important",
        top=2,
        vault=vault,
        boost_prefixes=["compass/"],
        demote_prefixes=["archives/"],
    )
    assert [h.rel_path for h in hits] == [
        "compass/active.md",
        "archives/ancienne.md",
    ]

    # Le malus ne fait jamais disparaitre un resultat : s'il n'y a rien de
    # mieux, l'archive degradee reste trouvee.
    hits = search_vault(
        db, "poussiere", top=1, vault=vault, demote_prefixes=["archives/"]
    )
    assert [h.rel_path for h in hits] == ["archives/ancienne.md"]


def test_search_cli_boost_demote_and_live_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    vault = tmp_path / "vault"
    write_note(
        vault / "archives/ancienne.md",
        "# Note\nle mot cle important revient important deux fois ici\n",
    )
    write_note(
        vault / "compass/active.md",
        "# Note\nle mot cle important n apparait qu une seule fois ici\n",
    )
    db = tmp_path / "brain.db"
    index_vault(vault, db, ["."])

    code = main(
        [
            "search",
            "important",
            "--vault",
            str(vault),
            "--db",
            str(db),
            "--boost-prefix",
            "compass/",
            "--demote-prefix",
            "archives/",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    lines = [line for line in out.splitlines() if " > " in line]
    assert lines[0].startswith("compass/active.md >")
    assert lines[1].startswith("archives/ancienne.md >")

    # --live-only : seuls les chemins boostes remontent.
    code = main(
        [
            "search",
            "important",
            "--vault",
            str(vault),
            "--db",
            str(db),
            "--boost-prefix",
            "compass/",
            "--live-only",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "compass/active.md >" in out
    assert "archives/ancienne.md" not in out


def test_default_prefix_lists_are_generic() -> None:
    """Listes par defaut purement generiques : aucun nom de projet prive."""
    forbidden = "prospec" + "tion"  # construit : le scan du depot ne doit pas voir le littéral
    assert "compass/" in DEFAULT_BOOST_PREFIXES
    assert "archives/" in DEFAULT_DEMOTE_PREFIXES
    assert not any(forbidden in prefix.lower() for prefix in DEFAULT_BOOST_PREFIXES)
    assert not any(forbidden in prefix.lower() for prefix in DEFAULT_DEMOTE_PREFIXES)


def test_live_only_keeps_only_boosted_paths(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    write_note(
        vault / "00-Cockpit" / "etat.md",
        "# Etat courant\nle deploiement actif est la maquette\n",
    )
    write_note(
        vault / "archives" / "vieux.md",
        "# Vieux plan\nle deploiement etait l ancienne version\n",
    )
    db = tmp_path / "brain.db"
    index_vault(vault, db, ["."])

    # Sans --live-only, les deux notes repondent.
    assert {h.rel_path for h in search_vault(db, "deploiement", top=5, vault=vault)} == {
        "00-Cockpit/etat.md",
        "archives/vieux.md",
    }

    # Avec --live-only (liste boostee par defaut), seule la note vivante reste.
    hits = search_vault(db, "deploiement", top=5, vault=vault, live_only=True)
    assert [h.rel_path for h in hits] == ["00-Cockpit/etat.md"]


# --------------------------------------------------------------------------
# Extraits centres sur le terme le plus rare
# --------------------------------------------------------------------------

def test_snippet_centers_on_rarest_token(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    note = (
        "# Note\n"
        "note note note note note note note note note note note note note note\n"
        "le diagnostic du reseau a echoue a cause du cache DNS local perime\n"
        "note note note note note note note note note note note note note note\n"
    )
    write_note(vault / "note.md", note)
    db = tmp_path / "brain.db"
    index_vault(vault, db, ["."])

    hits = search_vault(db, "note diagnostic", top=1, vault=vault)
    assert len(hits) == 1
    # L'extrait est centre sur « diagnostic » (rare), pas sur « note »
    # (sur-represente) ni sur le debut de la section.
    assert "diagnostic" in hits[0].snippet
    assert "cache DNS" in hits[0].snippet


# --------------------------------------------------------------------------
# Tokenisation alignée sur SQLite FTS5 (unicode61) : termes alphanumériques
# --------------------------------------------------------------------------

def test_tokenizer_matches_fts5_on_alphanumeric_terms() -> None:
    """Memes classes Unicode que FTS5 ``unicode61`` : jamais d'eclatement."""
    assert _TOKEN_RE.findall("RGPD B2B F12 Q8 utf8 524") == [
        "RGPD", "B2B", "F12", "Q8", "utf8", "524",
    ]
    # L'underscore est un separateur FTS5 : B_TOKEN -> B + TOKEN.
    assert _TOKEN_RE.findall("B_TOKEN") == ["B", "TOKEN"]
    # Mots outils courts retires, termes techniques jamais filtres.
    assert _query_tokens("j d l c s n m t qu B2B 524 F12") == ["B2B", "524", "F12"]
    for stop in ("j", "d", "l", "c", "s", "n", "m", "t", "qu"):
        assert stop in FR_STOPWORDS
    for technical in ("B2B", "524", "F12", "Q8", "utf8"):
        assert technical.lower() not in FR_STOPWORDS


def test_alphanumeric_query_ranks_real_term_over_lookalikes(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    write_note(
        vault / "00-Cockpit" / "conformite.md",
        "# Contrat\n"
        "## Mention RGPD B2B\n"
        "la mention rgpd b2b est affichee en pied de page contractuel\n",
    )
    write_note(
        vault / "b" / "templates.md",
        "# Gabarits\nle gabarit B_TOKEN est un espaceur de mise en page\n",
    )
    write_note(
        vault / "brut.md",
        "# Brut\n" + "b2b " * 60 + "rien d'autre dans cette note\n",
    )
    db = tmp_path / "brain.db"
    index_vault(vault, db, ["."])

    hits = search_vault(db, "RGPD B2B", top=3, vault=vault)
    assert hits, "la mention doit remonter"
    assert hits[0].rel_path == "00-Cockpit/conformite.md"
    assert hits[0].section_title == "Mention RGPD B2B"
    assert "b2b" in hits[0].snippet.lower()
    # « B2B » n'est plus eclate en « B » : B_TOKEN (tokens B + TOKEN) et
    # b/templates ne peuvent plus se glisser dans la requete.
    assert "b/templates.md" not in [h.rel_path for h in hits]


# --------------------------------------------------------------------------
# Découpage en chunks et extraits : jamais de coupure en plein mot
# --------------------------------------------------------------------------

def _chunks_of(db_path: Path, rel_path: str) -> list[tuple[int, str]]:
    conn = sqlite3.connect(db_path)
    try:
        return [
            (row[0], row[1])
            for row in conn.execute(
                "SELECT line_start, content FROM chunks WHERE rel_path = ? ORDER BY id",
                (rel_path,),
            )
        ]
    finally:
        conn.close()


def _on_word_boundaries(full_text: str, piece: str) -> bool:
    """Le morceau ``piece`` ne coupe aucun mot du texte complet.

    Verifie dans le texte d'origine (pas dans le morceau seul) : le mot
    Unicode qui englobe le premier caractere du morceau doit demarrer
    exactement sur lui, et celui qui englobe le dernier doit finir
    exactement avec lui.
    """
    index = full_text.find(piece)
    if index == -1:
        return False

    def word_at(position: int):
        for match in _TOKEN_RE.finditer(full_text):
            if match.start() <= position < match.end():
                return match
            if match.start() > position:
                return None
        return None

    first = word_at(index)
    if first is not None and first.start() != index:
        return False
    last = word_at(index + len(piece) - 1)
    return last is None or last.end() == index + len(piece)


def test_chunks_never_cut_words_and_keep_real_line_starts(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    # Une section > 1 700 caracteres : decoupee en sous-chunks aux frontieres
    # de ligne/mot, chacun avec son line_start reel dans le fichier.
    lignes = [
        f"ligne {i} diagnostic passerelle reseau parametre {i} " + "x" * 40
        for i in range(1, 21)
    ]
    write_note(vault / "journal.md", "# Journal\n" + "\n".join(lignes) + "\n")
    db = tmp_path / "brain.db"
    index_vault(vault, db, ["."])

    chunks = _chunks_of(db, "journal.md")
    assert len(chunks) >= 2  # la section longue est bien decoupee
    full_text = (vault / "journal.md").read_text(encoding="utf-8")
    lines_note = full_text.splitlines()
    for line_start, content in chunks:
        assert len(content) <= MAX_CHUNK_CHARS
        # Aucune coupe en plein mot : le chunk commence et finit sur une
        # frontiere de mot Unicode (verifiee dans le texte d'origine).
        assert content == content.strip()
        assert _on_word_boundaries(full_text, content), "coupe en plein mot"
        # Le line_start annonce la vraie ligne du fichier : la premiere
        # ligne du chunk est un suffixe (egalite si debut de ligne) de la
        # ligne annoncee.
        assert content.splitlines()[0] in lines_note[line_start - 1]

    # Un terme en fin de section (derriere la premiere frontiere de
    # decoupage) reste retrouve et verifie sur disque.
    hits = search_vault(db, "diagnostic passerelle", top=3, vault=vault)
    assert hits
    assert hits[0].section_title == "Journal"


def test_reindex_replaces_old_short_chunks(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    # Corps > 1 200 caracteres : la section est decoupee, puis modifiee et
    # reindexee — les anciens fragments courts doivent tous disparaitre.
    lignes = [f"suivi ligne {i} " + "y" * 40 for i in range(1, 31)]
    note = write_note(vault / "journal.md", "# Journal\n" + "\n".join(lignes) + "\n")
    db = tmp_path / "brain.db"
    index_vault(vault, db, ["."])

    def max_chunk_len() -> int:
        conn = sqlite3.connect(db)
        try:
            return conn.execute("SELECT MAX(LENGTH(content)) FROM chunks").fetchone()[0]
        finally:
            conn.close()

    # L'ancienne taille de fenetre (160 car.) ne doit plus jamais reapparaitre.
    assert max_chunk_len() > 160

    note.write_text("# Journal\n" + "\n".join(l + " bis" for l in lignes) + "\n", encoding="utf-8")
    summary = index_vault(vault, db, ["."])
    assert (summary.indexed, summary.unchanged, summary.removed) == (1, 0, 0)
    conn = sqlite3.connect(db)
    try:
        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] >= 2
        assert conn.execute(
            "SELECT COUNT(*) FROM chunks_fts f JOIN chunks c ON c.id = f.rowid "
            "WHERE LENGTH(c.content) <= 160"
        ).fetchone()[0] == 0
    finally:
        conn.close()
    assert max_chunk_len() > 160


def test_snippets_never_cut_words_midway(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    # Section > 1 700 caracteres, une seule ligne : l'extrait doit etre cale
    # sur des frontieres de mot, ni au debut ni a la fin.
    mots = " ".join(f"terme{i}" for i in range(1, 241))
    write_note(vault / "dense.md", f"# Dense\n{mots} diagnostic reseau\n")
    db = tmp_path / "brain.db"
    index_vault(vault, db, ["."])

    full_text = (vault / "dense.md").read_text(encoding="utf-8")
    chunks = _chunks_of(db, "dense.md")
    assert len(chunks) >= 2
    for _, content in chunks:
        assert _on_word_boundaries(full_text, content), "chunk coupe en plein mot"

    hits = search_vault(db, "diagnostic", top=3, vault=vault)
    assert hits
    for hit in hits:
        body = hit.snippet.strip("…")
        assert body == body.strip()
        assert "diagnostic" in hit.snippet
        # L'extrait est un passage continu du fichier, cale sur des
        # frontieres de mot aux deux bouts (verifie dans le texte source).
        assert _on_word_boundaries(full_text, body), "extrait coupe en plein mot"


# --------------------------------------------------------------------------
# Passe AND : termes tres eloignes dans une meme section (> 300 caracteres)
# --------------------------------------------------------------------------

def test_and_pass_matches_terms_far_apart(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    write_note(
        vault / "loin.md",
        "# Eloigne\nle premier terme alpha "
        + "remplissage " * 40
        + " puis le second terme beta plus loin\n",
    )
    write_note(
        vault / "proche.md",
        "# Proche\nalpha beta cote a cote\n",
    )
    db = tmp_path / "brain.db"
    index_vault(vault, db, ["."])

    # FTS5 est non positionnel : la passe AND doit retrouver la section ou
    # les deux termes sont separes de plus de 300 caracteres.
    assert len("remplissage " * 40) > 300
    hits = search_vault(db, "alpha beta", top=2, vault=vault)
    assert {h.rel_path for h in hits} == {"loin.md", "proche.md"}
    loin = [h for h in hits if h.rel_path == "loin.md"][0]
    assert loin.section_title == "Eloigne"
    assert "alpha" in loin.snippet or "beta" in loin.snippet


# --------------------------------------------------------------------------
# --live-only : filtre SQL avant LIMIT, jamais evince par le bassin AND
# --------------------------------------------------------------------------

def test_live_only_survives_better_ranked_non_live_chunks(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    write_note(
        vault / "00-Cockpit" / "etat.md",
        "# Etat courant\ndeploiement maquette en cours de revue\n",
    )
    # 35 chunks non-live, tous mieux classes au BM25 brut que la note
    # vivante : sans filtre SQL avant LIMIT, ils saturent le bassin AND
    # (max(top*5, 25)) et la note vivante disparait.
    for i in range(35):
        write_note(
            vault / "archives" / f"vieux-{i}.md",
            f"# Vieux plan {i}\n" + "deploiement " * 12 + f"archive numero {i}\n",
        )
    db = tmp_path / "brain.db"
    index_vault(vault, db, ["."])

    # Sans --live-only, la note vivante est evincee du bassin : absente.
    plain = search_vault(db, "deploiement", top=3, vault=vault)
    assert "00-Cockpit/etat.md" not in [h.rel_path for h in plain]

    # Avec --live-only, le filtre SQL (avant ORDER BY/LIMIT) la fait remonter.
    hits = search_vault(db, "deploiement", top=3, vault=vault, live_only=True)
    assert [h.rel_path for h in hits] == ["00-Cockpit/etat.md"]

    # Prefixe booste personnalise : meme garantie.
    hits = search_vault(
        db,
        "deploiement",
        top=3,
        vault=vault,
        boost_prefixes=["00-Cockpit/"],
        live_only=True,
    )
    assert [h.rel_path for h in hits] == ["00-Cockpit/etat.md"]


# --------------------------------------------------------------------------
# Non-régression : sections en fin de très longs fichiers (> 1 700 lignes)
# --------------------------------------------------------------------------

def test_sections_at_end_of_very_long_file_are_indexed(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    # 1 800 lignes : un long corps, une section perdue au milieu, puis une
    # section toute en fin de fichier — les deux doivent être indexées ET
    # vérifiables sur disque.
    corps = "\n".join(f"remplissage de suivi ligne {i}" for i in range(1, 1790))
    write_note(
        vault / "tres-long.md",
        "# Journal\n" + corps + "\n"
        "# Section du milieu\nreleve intermediaire capteur\n"
        "# Section de fin\nincident resolu par bascule du passerelle reseau\n",
    )
    db = tmp_path / "brain.db"
    summary = index_vault(vault, db, ["."])
    assert summary.indexed == 1
    assert summary.chunks_total > 1  # la longue section est bien découpée

    conn = sqlite3.connect(db)
    try:
        titles = {
            row[0]
            for row in conn.execute(
                "SELECT DISTINCT section_title FROM chunks WHERE rel_path = 'tres-long.md'"
            )
        }
    finally:
        conn.close()
    assert {"Section du milieu", "Section de fin"} <= titles

    # Recherche + vérification disque : les sections de fin remontent avec
    # leur vrai line_start (> 1 700), pas de faux rejet.
    hits = search_vault(db, "incident passerelle", top=3, vault=vault)
    assert [h.section_title for h in hits] == ["Section de fin"]
    assert hits[0].line_start > 1700

    hits = search_vault(db, "releve capteur", top=3, vault=vault)
    assert [h.section_title for h in hits] == ["Section du milieu"]


# --------------------------------------------------------------------------
# Ask : repli propre quand Ollama est hors ligne (HTTP bouchonné)
# --------------------------------------------------------------------------

class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


@pytest.fixture
def indexed_demo_db(tmp_path: Path) -> Path:
    db = tmp_path / "brain.db"
    index_vault(DEMO_VAULT, db, ["."])
    return db


def test_ask_ollama_offline_returns_none(monkeypatch: pytest.MonkeyPatch, indexed_demo_db: Path) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise urllib.error.URLError("connexion refusée")

    monkeypatch.setattr("urllib.request.urlopen", refuse)
    assert ask_ollama("question", [], "http://127.0.0.1:9", "modele") is None
    hits = search_vault(indexed_demo_db, "VRAM", top=5, vault=DEMO_VAULT)
    assert ask_ollama("combien de VRAM ?", hits, "http://127.0.0.1:9", "modele") is None


def test_ask_ollama_timeout_returns_none(monkeypatch: pytest.MonkeyPatch, indexed_demo_db: Path) -> None:
    def expire(*args: object, **kwargs: object) -> None:
        raise TimeoutError("timeout")

    monkeypatch.setattr("urllib.request.urlopen", expire)
    hits = search_vault(indexed_demo_db, "VRAM", top=5, vault=DEMO_VAULT)
    assert hits
    assert ask_ollama("combien de VRAM ?", hits, "http://127.0.0.1:9", "modele") is None


def test_ask_cli_prints_fallback_then_sources(
    monkeypatch: pytest.MonkeyPatch, indexed_demo_db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise urllib.error.URLError("ollama hors ligne")

    monkeypatch.setattr("urllib.request.urlopen", refuse)
    code = main(
        [
            "ask",
            "combien de VRAM occupe le modèle 14B ?",
            "--vault",
            str(DEMO_VAULT),
            "--db",
            str(indexed_demo_db),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert OLLAMA_FALLBACK in out
    assert "01-Projets/ollama-env.md >" in out  # extraits locaux sourcés


def test_ask_cli_uses_local_answer_when_ollama_responds(
    monkeypatch: pytest.MonkeyPatch, indexed_demo_db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def repond(request, timeout=None):  # noqa: ANN001, ANN001
        payload = json.loads(request.data.decode("utf-8"))
        assert payload["stream"] is False
        return _FakeResponse({"response": "Environ 10,5 Go sur 12 (source : ollama-env)."})

    monkeypatch.setattr("urllib.request.urlopen", repond)
    code = main(
        [
            "ask",
            "combien de VRAM occupe le modèle 14B ?",
            "--vault",
            str(DEMO_VAULT),
            "--db",
            str(indexed_demo_db),
            "--ollama-url",
            "http://127.0.0.1:9",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "Environ 10,5 Go" in out
    assert OLLAMA_FALLBACK not in out


# --------------------------------------------------------------------------
# Benchmark eval : Recall@3 >= 8/10 sur le coffre de démo
# --------------------------------------------------------------------------

def test_search_cli_accepts_query_starting_with_dashes(
    indexed_demo_db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        ["search", "--preflight", "--vault", str(DEMO_VAULT), "--db", str(indexed_demo_db), "--top", "2"]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "01-Projets/pipeline-revue.md > Preflight (ligne 13)" in out


def test_eval_benchmark_recall_at_least_8(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "eval",
            "--vault",
            str(DEMO_VAULT),
            "--questions",
            str(EVAL_QUESTIONS),
            "--db",
            str(tmp_path / "eval.db"),
        ]
    )
    out = capsys.readouterr().out
    line = [l for l in out.splitlines() if l.startswith("Recall@3 :")][0]
    passed, total = (int(x) for x in line.split(":")[1].split("/"))
    assert total == 10
    assert passed >= 8
    assert code == 0


def test_repository_contains_no_personal_data() -> None:
    """Garde-fou publication : aucune IP réelle, chemin utilisateur, e-mail
    ni nom de projet privé dans les fichiers suivis.

    Les valeurs interdites sont dérivées de l'environnement au moment du
    test — rien de personnel n'est écrit en dur dans le dépôt. Seuls des
    gabarits d'adresses sont tolérés (``100.x.y.z``, ``192.168.x.y``) : une
    IP littérale complète (4 octets numériques) est refusée.
    """
    import re

    username = Path.home().name
    full_ipv4 = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
    email_re = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
    private_project = "prospec" + "tion"  # construit : le test ne doit pas se signaler lui-meme
    scanned = [
        *(ROOT / name for name in ("README.md", "LICENSE", "brain.py")),
        *(
            path
            for base in (ROOT / "examples", ROOT / "src", ROOT / "tests")
            for path in base.rglob("*")
            if path.is_file()
            and path.suffix in {".py", ".md", ".json"}
            and "__pycache__" not in path.parts
        ),
    ]
    assert scanned, "aucun fichier scanné"
    for path in scanned:
        text = path.read_text(encoding="utf-8", errors="replace")
        offenders = [
            m.group(0) for m in full_ipv4.finditer(text)
            if not m.group(0).startswith("127.")
        ]
        assert not offenders, f"IP littérale {offenders[0]} trouvée dans {path}"
        assert not email_re.search(text), f"e-mail trouvé dans {path}"
        assert private_project not in text.lower(), (
            f"nom de projet privé trouvé dans {path}"
        )
        if len(username) >= 4:
            assert username not in text, f"chemin utilisateur trouvé dans {path}"
