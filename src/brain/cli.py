"""Interface CLI en lecture seule du moteur de mémoire locale.

Usage :
    python -m brain index  --vault <chemin> --db <chemin> [--allow DIR ...] [--exclude MOTIF ...]
    python -m brain search "<requete>" --vault <chemin> --db <chemin> [--top 5]
        [--boost-prefix P ...] [--demote-prefix P ...] [--live-only]
    python -m brain ask    "<question>" --vault <chemin> --db <chemin> [--model M]
        [--boost-prefix P ...] [--demote-prefix P ...] [--live-only]
    python -m brain eval   --vault examples/demo_vault --questions examples/eval_questions.json

Aucune donnée personnelle en dur : chemins et endpoint Ollama viennent des
arguments CLI ou des variables d'environnement ``BRAIN_VAULT_PATH``,
``BRAIN_DB_PATH`` et ``OLLAMA_HOST``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Sequence

from .indexer import index_vault
from .search import (
    DEFAULT_BOOST_PREFIXES,
    DEFAULT_DEMOTE_PREFIXES,
    Hit,
    search_vault,
)

#: Endpoint Ollama par défaut (local uniquement — jamais de repli cloud).
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"

#: Modèle de synthèse par défaut.
DEFAULT_MODEL = "qwen2.5-coder:14b"

#: Timeout court : si Ollama ne répond pas, on retombe sur les extraits locaux.
OLLAMA_TIMEOUT = 3.0

#: Message de repli affiché quand la synthèse locale est impossible.
OLLAMA_FALLBACK = "[Ollama indisponible — extraits locaux uniquement]"

#: Nombre de passages FTS5 transmis à la synthèse.
ASK_TOP_K = 5


def _resolve_vault(args: argparse.Namespace) -> Path:
    raw = args.vault or os.environ.get("BRAIN_VAULT_PATH")
    if not raw:
        raise SystemExit(
            "erreur : chemin du coffre requis (--vault ou BRAIN_VAULT_PATH)"
        )
    return Path(raw)


def _resolve_db(args: argparse.Namespace) -> Path:
    raw = args.db or os.environ.get("BRAIN_DB_PATH") or "brain.db"
    return Path(raw)


def _resolve_ollama_url(args: argparse.Namespace) -> str:
    if getattr(args, "ollama_url", None):
        return args.ollama_url.rstrip("/")
    env = os.environ.get("OLLAMA_HOST")
    if env:
        if "://" not in env:
            env = "http://" + env
        return env.rstrip("/")
    return DEFAULT_OLLAMA_URL


def _format_hit(hit: Hit) -> str:
    section = hit.section_title or "(intro)"
    return f"{hit.rel_path} > {section} (ligne {hit.line_start}) : {hit.snippet}"


def _print_hits(hits: Sequence[Hit]) -> None:
    if not hits:
        print("Aucun résultat.")
        return
    for hit in hits:
        print(_format_hit(hit))


def cmd_index(args: argparse.Namespace) -> int:
    vault = _resolve_vault(args)
    db = _resolve_db(args)
    allow = list(args.allow) if args.allow else ["."]
    exclude = list(args.exclude) if args.exclude else None
    summary = index_vault(vault, db, allow, exclude)
    print(
        f"indexation : indexed={summary.indexed} unchanged={summary.unchanged} "
        f"removed={summary.removed} chunks_total={summary.chunks_total}"
    )
    return 0


def _ranking_options(args: argparse.Namespace) -> dict:
    """Options de classement communes à ``search`` et ``ask``.

    ``--boost-prefix`` / ``--demote-prefix`` non fournis -> listes génériques
    par défaut (``DEFAULT_BOOST_PREFIXES`` / ``DEFAULT_DEMOTE_PREFIXES``).
    """
    return {
        "boost_prefixes": list(args.boost_prefix) if args.boost_prefix else None,
        "demote_prefixes": list(args.demote_prefix) if args.demote_prefix else None,
        "live_only": bool(args.live_only),
    }


def cmd_search(args: argparse.Namespace) -> int:
    vault = _resolve_vault(args)
    db = _resolve_db(args)
    hits = search_vault(
        db, args.query, top=args.top, vault=vault, **_ranking_options(args)
    )
    _print_hits(hits)
    return 0


def ask_ollama(
    question: str,
    context: Sequence[Hit],
    url: str,
    model: str,
    timeout: float = OLLAMA_TIMEOUT,
) -> str | None:
    """Prépare une synthèse courte via ``POST /api/generate`` (Ollama local).

    Retourne ``None`` si l'endpoint est injoignable, expire ou renvoie une
    erreur — **aucun repli cloud**, jamais.
    """
    if not context:
        return None
    passages = "\n".join(_format_hit(hit) for hit in context)
    prompt = (
        "Réponds en 3 phrases maximum, uniquement à partir des passages "
        "ci-dessous, en citant les fichiers sources. Si l'information est "
        "absente, écris « information absente du coffre ».\n\n"
        f"Passages :\n{passages}\n\nQuestion : {question}\n"
        "Réponse :"
    )
    payload = json.dumps(
        {"model": model, "prompt": prompt, "stream": False}
    ).encode("utf-8")
    request = urllib.request.Request(
        url.rstrip("/") + "/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None
    text = (body.get("response") or "").strip()
    return text or None


def cmd_ask(args: argparse.Namespace) -> int:
    vault = _resolve_vault(args)
    db = _resolve_db(args)
    hits = search_vault(
        db, args.question, top=ASK_TOP_K, vault=vault, **_ranking_options(args)
    )
    answer = ask_ollama(
        args.question, hits, _resolve_ollama_url(args), args.model
    )
    if answer is None:
        print(OLLAMA_FALLBACK)
    else:
        print(answer)
    print()
    _print_hits(hits)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    vault = _resolve_vault(args)
    db = _resolve_db(args)
    questions_path = Path(args.questions)
    if not questions_path.is_file():
        raise SystemExit(f"erreur : fichier de questions introuvable : {questions_path}")
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    index_vault(vault, db, [args.allow])
    hits_needed = max(3, args.k)
    passed = 0
    for item in questions:
        hits = search_vault(db, item["question"], top=hits_needed, vault=vault)
        top_files = [hit.rel_path for hit in hits[: args.k]]
        ok = item["expected_file"] in top_files
        passed += ok
        mark = "OK  " if ok else "MISS"
        print(f"[{mark}] {item['question']}")
        print(f"       attendu : {item['expected_file']} | top{args.k} : {top_files}")
    total = len(questions)
    print(f"Recall@{args.k} : {passed}/{total}")
    return 0 if passed >= args.min_pass else 1


def _add_ranking_arguments(parser: argparse.ArgumentParser) -> None:
    """Options de classement communes à ``search`` et ``ask``."""
    parser.add_argument(
        "--boost-prefix",
        action="append",
        metavar="MOTIF",
        help="préfixe de chemin prioritaire (bonus de classement) ; "
        "répéter l'option pour plusieurs préfixes ; remplace les défauts "
        f"génériques {list(DEFAULT_BOOST_PREFIXES)}",
    )
    parser.add_argument(
        "--demote-prefix",
        action="append",
        metavar="MOTIF",
        help="préfixe de chemin d'archive (malus de classement, reste "
        "trouvé s'il n'y a rien de mieux) ; répéter l'option pour "
        "plusieurs préfixes ; remplace les défauts génériques "
        f"{list(DEFAULT_DEMOTE_PREFIXES)}",
    )
    parser.add_argument(
        "--live-only",
        action="store_true",
        help="ne renvoyer que les chemins correspondant aux préfixes boostés "
        "(pratique pour les questions d'état courant)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brain",
        description="Moteur de mémoire locale consultable (lecture seule, SQLite FTS5).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="indexe incrémentalement les notes Markdown")
    p_index.add_argument("--vault", help="chemin du coffre (ou BRAIN_VAULT_PATH)")
    p_index.add_argument("--db", help="chemin de la base SQLite (ou BRAIN_DB_PATH, défaut : brain.db)")
    p_index.add_argument(
        "--allow",
        nargs="+",
        metavar="DIR",
        help="sous-dossiers autorisés (défaut : ['.'])",
    )
    p_index.add_argument(
        "--exclude",
        nargs="+",
        metavar="MOTIF",
        help="dossiers/sous-chemins à exclure (ex. tests examples/demo_vault "
        "'*/examples/demo_vault') ; les notes déjà indexées qui correspondent "
        "sont purgées",
    )
    p_index.set_defaults(func=cmd_index)

    p_search = sub.add_parser("search", help="recherche BM25 avec citations sourcées")
    p_search.add_argument("query")
    p_search.add_argument("--vault", help="chemin du coffre (ou BRAIN_VAULT_PATH)")
    p_search.add_argument("--db", help="chemin de la base SQLite (ou BRAIN_DB_PATH, défaut : brain.db)")
    p_search.add_argument("--top", type=int, default=5, help="nombre de résultats")
    _add_ranking_arguments(p_search)
    p_search.set_defaults(func=cmd_search)

    p_ask = sub.add_parser("ask", help="synthèse courte via Ollama local, sinon extraits")
    p_ask.add_argument("question")
    p_ask.add_argument("--vault", help="chemin du coffre (ou BRAIN_VAULT_PATH)")
    p_ask.add_argument("--db", help="chemin de la base SQLite (ou BRAIN_DB_PATH, défaut : brain.db)")
    p_ask.add_argument("--model", default=DEFAULT_MODEL, help="modèle Ollama")
    p_ask.add_argument(
        "--ollama-url",
        help=f"endpoint Ollama (défaut : {DEFAULT_OLLAMA_URL} ou OLLAMA_HOST)",
    )
    _add_ranking_arguments(p_ask)
    p_ask.set_defaults(func=cmd_ask)

    p_eval = sub.add_parser("eval", help="benchmark Recall@k sur un jeu de questions")
    p_eval.add_argument("--vault", help="chemin du coffre (ou BRAIN_VAULT_PATH)")
    p_eval.add_argument("--db", help="chemin de la base SQLite (ou BRAIN_DB_PATH, défaut : brain.db)")
    p_eval.add_argument("--questions", required=True, help="fichier JSON de questions")
    p_eval.add_argument("--allow", default=".", help="sous-dossier autorisé")
    p_eval.add_argument("--k", type=int, default=3, help="profondeur du rappel")
    p_eval.add_argument("--min-pass", type=int, default=8, help="seuil de réussite")
    p_eval.set_defaults(func=cmd_eval)
    return parser


#: Commandes dont le premier argument positionnel est une requête libre.
_QUERY_COMMANDS = ("search", "ask")

#: Options attendues pour ces commandes (le reste = requête, même si "--x").
_VALUE_FLAGS = (
    "--vault",
    "--db",
    "--top",
    "--model",
    "--ollama-url",
    "--boost-prefix",
    "--demote-prefix",
)

#: Options sans valeur (à garder telles quelles devant la requête).
_FLAG_FLAGS = ("--live-only",)


def _protect_query(argv: list[str]) -> list[str]:
    """Autorise les requêtes commençant par ``-`` (ex. ``--preflight``).

    Les options connues sont gardées, la requête est déplacée après ``--``
    pour qu'argparse ne l'interprète jamais comme un flag.
    """
    if not argv or argv[0] not in _QUERY_COMMANDS:
        return argv
    options: list[str] = []
    query: list[str] = []
    index = 1
    while index < len(argv):
        token = argv[index]
        if token in _VALUE_FLAGS and index + 1 < len(argv):
            options.extend([token, argv[index + 1]])
            index += 2
        elif token in _FLAG_FLAGS:
            options.append(token)
            index += 1
        else:
            query.append(token)
            index += 1
    return [argv[0], *options, "--", *query] if query else argv


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(_protect_query(list(sys.argv[1:] if argv is None else list(argv))))
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
