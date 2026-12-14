# AGENTS.md — <PROJET>

> Modèle à copier/adapter à la racine du projet. Placeholders : `<USER>`
> (nom d'utilisateur machine), `<PROJET>` (nom du dépôt).

## Environnement

- OS : Windows (PowerShell uniquement). Venv : `.\.venv\Scripts\Activate.ps1`
- Chemin de travail : `C:\<USER>\<PROJET>`
- IA hybride : modèles locaux `local-ollama/*` (GPU distant), modèles Cloud
  `cloud-gateway/*` — voir `config/opencode.example.jsonc`.
- Tests : `.\.venv\Scripts\python.exe -m pytest tests/ -q --tb=line` (obligatoire).

## Rôles des agents (séparation lecture / écriture)

| Agent | Droits | Mission |
|---|---|---|
| `orchestrateur` | écriture via les autres agents | découpe l'objectif en tickets, route, fusionne |
| `explorer` | **lecture seule** | cartographie le code, répond aux questions de structure |
| `coder` | écriture **des seuls fichiers assignés** | implémentation d'un ticket |
| `tester` | exécution de tests uniquement | écrit/lance les tests ciblés, renvoie un bilan court |
| `reviewer` | **lecture seule** + `git diff` | contrôle, verdict `APPROVED` / `REJECTED` |

Interdictions transverses :

- Toute transition d'état ou d'état de données passe par la couche dédiée
  (ex. `db.transition()`), jamais par un `UPDATE` direct dans un script.
- Ne jamais toucher les fichiers marqués « protégés » ni les secrets
  (`.env`, clés) ; les secrets se lisent par `{env:...}`.
- Ne jamais lancer d'effet réel (envoi réseau, écriture de production) sans
  un mode `--dry-run` validé d'abord.

## Vérification par tests automatisés

- Toujours valider un module avec `--limit 10` avant un lancement complet.
- Un ticket est `DONE` uniquement si les tests ciblés passent :
  `pytest tests/test_<module>.py -q --tb=line` (max 5 tests nouveaux par module).
- Interdiction de déclarer un succès sans sortie de commande le prouvant.

## Boucle de revue (obligatoire avant commit)

```text
1. coder livre  →  git diff limité aux fichiers du ticket
2. tester lance →  pytest -q --tb=line (sortie collée dans le rapport)
3. reviewer     →  verdict APPROVED / REJECTED dans cockpit_state.json
4. gate         →  scripts/sync_cockpit.py sort en exit 1 si l'arbre git est
                   sale hors périmètre OU si "verdict": "APPROVED" est absent
5. commit       →  un ticket = un commit, message <type>: <résumé>
```

## Routage des modèles (sobriété)

- Micro-tâches et explorations : `local-ollama/qwen3:8b` (gratuit, < 2 s).
- Génération de code volumineuse : `local-ollama/qwen2.5-coder:14b`.
- Conception, revue, arbitrages : `cloud-gateway/frontier-large`.
- Repli automatique local → Cloud si l'endpoint GPU ne répond pas sous 2 s.
- Contextes > 100k tokens : uniquement `cloud-gateway/frontier-long-context`.
