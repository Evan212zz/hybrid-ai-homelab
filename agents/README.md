# agents/ — Encadrer des agents IA par le prompt

Ce dossier contient un **modèle d'instructions système** (`AGENTS.example.md`)
à placer à la racine de vos projets pour piloter des agents OpenCode (ou
tout agent respectant la convention `AGENTS.md`).

## Principe

Un agent LLM seul dérive : il modifie ce qu'il ne devrait pas, déclare un
travail « fini » sans l'avoir vérifié, et relance indéfiniment. Le fichier
`AGENTS.md` le cadre avec trois disciplines :

1. **Séparation lecture / écriture** — les agents de cartographie et de revue
   sont en lecture seule ; l'écriture est bornée aux fichiers assignés.
2. **Vérification par tests automatisés** — aucune tâche n'est terminée sans
   une exécution de tests courte et explicite (`--limit`, `-q --tb=line`).
3. **Boucle de revue** — code → tests → revue par un second agent → verdict
   `APPROVED` → commit. Le verdict est une condition bloquante du commit.

## Utilisation

```text
1. Copier AGENTS.example.md à la racine du projet sous le nom AGENTS.md
2. Remplacer les placeholders (<USER>, <PROJET>, noms de tests)
3. Déclarer les sous-agents correspondant aux rôles décrits dans
   config/opencode.example.jsonc (section "agent")
```

Le modèle est volontairement générique : gardez-le **court** (< 100 lignes),
un fichier d'instructions que l'agent survole ne protège rien.
