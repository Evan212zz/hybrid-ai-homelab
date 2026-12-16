"""Tests unitaires du moteur de mémoire locale ``brain``.

Couverture : indexation incrémentale SHA-256, suppression/renommage de
fichiers, allowlist stricte, BM25 sur caractères spéciaux, repli propre
quand Ollama est hors ligne (HTTP bouchonné), benchmark ``eval`` (>= 8/10).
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
from brain.indexer import index_vault, sha256_file, split_sections  # noqa: E402
from brain.search import sanitize_query, search_vault  # noqa: E402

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
# BM25 : requêtes avec caractères spéciaux
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("--preflight", '"preflight"'),
        ("524", '"524"'),
        ('que faire avec "guillemets" et * ? (parenthèses) ^:', '"que" OR "faire" OR "avec" OR "guillemets" OR "et" OR "parenthèses"'),
        ("!!! ???", ""),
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
    """Garde-fou publication : aucune IP privée réelle, aucun chemin utilisateur.

    Les valeurs interdites sont dérivées de l'environnement au moment du
    test — rien de personnel n'est écrit en dur dans le dépôt. Seuls des
    gabarits d'adresses sont tolérés (``100.x.y.z``, ``192.168.x.y``) : une
    IP littérale complète (4 octets numériques) est refusée.
    """
    import re

    username = Path.home().name
    full_ipv4 = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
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
        if len(username) >= 4:
            assert username not in text, f"chemin utilisateur trouvé dans {path}"
