#!/usr/bin/env python3
"""Sonde un serveur Ollama expose en compatibilite OpenAI.

Script de la seule bibliotheque standard (urllib.request, json, time) :

- interroge l'endpoint ``GET <base_url>/models`` du serveur ;
- affiche les modeles declares/charges et leur taille si fournie ;
- mesure le temps de reponse (utile pour detecter un modele « froid »
  derriere un tunnel Tailscale).

Exemples :
    python scripts/check_cluster.py
    python scripts/check_cluster.py --url http://100.x.y.z:11434/v1
    python scripts/check_cluster.py --timeout 5 --json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

DEFAULT_URL = "http://localhost:11434/v1"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="check_cluster.py",
        description=(
            "Teste l'endpoint /models d'un serveur Ollama (API compatible "
            "OpenAI), affiche les modeles disponibles et mesure le temps "
            "de reponse."
        ),
        epilog=(
            "Exemple via le tunnel Tailscale : "
            "python scripts/check_cluster.py --url http://100.x.y.z:11434/v1"
        ),
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_URL,
        metavar="URL",
        help=(
            "URL de base de l'API compatible OpenAI (defaut : %(default)s). "
            "Remplacez localhost par l'adresse Tailscale du serveur GPU "
            "(100.x.y.z) en deploiement distribue."
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        metavar="SECONDES",
        help="Delai maximal de reponse HTTP en secondes (defaut : %(default)s).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Affiche aussi la reponse brute du serveur en JSON.",
    )
    return parser.parse_args(argv)


def query_models(base_url: str, timeout: float) -> tuple[list[dict], float]:
    """Interroge <base_url>/models et renvoie (modeles, latence_ms)."""
    url = base_url.rstrip("/") + "/models"
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return payload.get("data", []), elapsed_ms


def format_gigabytes(numerator: int) -> str:
    """Formate un nombre d'octets en gigaoctets (1 decimale)."""
    return f"{numerator / 1024**3:.1f} Go"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    endpoint = args.url.rstrip("/") + "/models"
    print(f"[cluster] sonde {endpoint} ...")

    try:
        models, elapsed_ms = query_models(args.url, args.timeout)
    except urllib.error.HTTPError as exc:
        print(f"[cluster] ERREUR HTTP {exc.code} sur {endpoint}", file=sys.stderr)
        return 1
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"[cluster] serveur injoignable : {exc}", file=sys.stderr)
        print(
            "[cluster] aide : demarrer 'scripts/start-ollama-gpu.ps1' sur le "
            "serveur GPU et verifier le tunnel (tailscale status).",
            file=sys.stderr,
        )
        return 1
    except json.JSONDecodeError:
        print(
            "[cluster] reponse JSON invalide : l'URL est-elle bien la base "
            "OpenAI (…/v1) d'Ollama ?",
            file=sys.stderr,
        )
        return 2

    if args.json:
        print(json.dumps(models, indent=2, ensure_ascii=False))

    if models:
        print(f"[cluster] {len(models)} modele(s) declare(s) par le serveur :")
        for entry in models:
            name = entry.get("id") or entry.get("model") or "inconnu"
            size = entry.get("size")
            suffix = f"  [{format_gigabytes(size)}]" if isinstance(size, int) else ""
            print(f"  - {name}{suffix}")
    else:
        print("[cluster] le serveur repond mais aucun modele n'est charge :")
        print("[cluster]   ollama pull qwen2.5-coder:14b && ollama pull qwen3:8b")

    seuil = args.timeout * 1000.0
    etat = "OK" if elapsed_ms < seuil else "TROP LENT"
    print(f"[cluster] temps de reponse : {elapsed_ms:.0f} ms [{etat}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
