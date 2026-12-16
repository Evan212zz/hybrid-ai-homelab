"""brain — moteur de mémoire locale consultable, en lecture seule.

V1 sobre et déterministe : SQLite FTS5 (BM25) + citations construites en
Python pur, synthèse optionnelle via Ollama local, aucun repli cloud.

Aucune donnée personnelle n'est codée en dur : les chemins du coffre
(``--vault`` / ``BRAIN_VAULT_PATH``), le chemin de la base (``--db``) et
l'endpoint Ollama (``--ollama-url`` / ``OLLAMA_HOST``) passent uniquement
par arguments CLI ou variables d'environnement.
"""

__version__ = "1.0.0"
