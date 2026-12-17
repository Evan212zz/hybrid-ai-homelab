# Hybrid AI Homelab

Je suis étudiant en 1ʳᵉ année de BTS SIO (option SISR) et j'ai bricolé ce labo IA
chez moi pour comprendre ce qui se passe vraiment quand un modèle ne tourne pas
chez quelqu'un d'autre.

Le montage est simple : une tour fixe avec une **RTX 3060 (12 Go de VRAM)** reste à
la maison avec **Ollama** dessus, et mon PC portable léger la rejoint via
**Tailscale** (un tunnel privé entre mes deux machines, rien d'exposé sur Internet).
Depuis le portable, les modèles locaux s'exécutent sur la tour et **OpenCode** s'en
sert pour m'assister pendant que je code. Quand le local ne suffit pas (gros
raisonnement, très long contexte), je bascule sur une API cloud.

Ce que ça m'apporte : une inférence gratuite, mon code qui reste à la maison, et
surtout l'apprentissage — l'assemblage du GPU, du réseau et des agents de code est
plus formateur que n'importe quel tutoriel.

> Toutes les valeurs sensibles de ce dépôt sont volontairement génériques :
> adresse Tailscale notée `100.x.y.z`, chemin utilisateur noté `<USER>`,
> gateway Cloud noté `cloud-gateway` / `LLM_GATEWAY_API_KEY`.

---

## 1. Le besoin

Je voulais utiliser des agents de code IA (OpenCode) partout avec mon portable,
**sans** :

- saturer une machine portable (pas de GPU dédié, autonomie, bruit, chaleur) ;
- payer systématiquement des appels Cloud pour des tâches banales (relecture,
  extractions JSON, tests) ;
- envoyer tout son code source chez un tiers (souveraineté des données).

La réponse : une **bascule intelligente par tâche**.

| Type de tâche | Cible | Pourquoi |
|---|---|---|
| Conception, raisonnement complexe, vision | Gateway Cloud (modèle frontière) | Qualité maximale, latence acceptable |
| Génération de code, gros volume de tokens | GPU local 14B quantifié | Gratuit, privé, débit soutenu |
| Micro-tâches (naming, formatage, tests) | GPU local 8B | Réponse < 2 s, coût nul |

## 2. Schéma d'architecture

```text
┌───────────────────────────────────┐                ┌────────────────────────────────────┐
│  Poste portable (CPU léger)       │   Tailscale    │  Serveur GPU Windows                │
│                                   │   WireGuard    │  RTX 3060 — 12 Go VRAM              │
│  OpenCode (CLI / IDE / Web)       │◄──────────────►│                                     │
│   • agent orchestrateur           │  overlay net   │  Ollama — API OpenAI :11434/v1      │
│   • commande /swarm → sous-agents │  100.x.y.z     │   • qwen2.5-coder:14b (GGUF Q4_K_M) │
│   • outils : éditeur, shell,      │                │   • qwen3:8b        (GGUF Q4_K_M)   │
│     tests, git                    │                │                                     │
└───────────────┬───────────────────┘                └─────────────────────────────────────┘
                │
                │  HTTPS — API compatible OpenAI
                ▼
        ┌───────────────────┐
        │  cloud-gateway    │   modèles frontières : raisonnement, vision, contexte long
        └───────────────────┘
```

Deux providers OpenAI-compatible déclarés dans OpenCode (`config/opencode.example.jsonc`) :

- `local-ollama/*` → le serveur GPU, joignable en local (`http://localhost:11434/v1`)
  ou via le tunnel Tailscale (`http://100.x.y.z:11434/v1`) ;
- `cloud-gateway/*` → le gateway Cloud, avec repli automatique si l'endpoint local
  est froid ou injoignable (timeout court côté client).

## 3. Choix techniques

### 3.1 Quantification GGUF (Q4–Q8) sur 12 Go de VRAM

Les modèles servis par Ollama sont des poids **GGUF quantifiés** : on accepte une
perte de qualité marginale contre un facteur 2 à 4 sur l'empreinte mémoire.

| Modèle | Quantization | Poids ≈ | Tient dans 12 Go ? | Rôle |
|---|---|---|---|---|
| `qwen2.5-coder:14b` | Q4_K_M | ~9,5 Go | ✅ (avec KV-cache q8_0) | agent de code principal |
| `qwen3:8b` | Q4_K_M | ~5,5 Go | ✅ (deux modèles co-résidents possibles) | micro-tâches, sous-agents |
| `qwen3:8b` | Q8_0 | ~8,5 Go | ⚠️ limite (contexte court) | qualité max sur petits contextes |
| 32B class | Q4_K_M | ~19 Go | ❌ | réservé au Cloud |

Règle empirique : **Q4_K_M par défaut**, Q8_0 uniquement quand un petit modèle
doit tenir un contexte court avec la meilleure fidélité possible.

### 3.2 Optimisation mémoire côté serveur

Le budget VRAM se joue surtout sur le **KV-cache**, pas seulement sur les poids :

| Variable | Effet |
|---|---|
| `OLLAMA_FLASH_ATTENTION=1` | active l'attention flash : réduit la mémoire intermédiaire et accélère le préfill |
| `OLLAMA_KV_CACHE_TYPE=q8_0` | quantifie le KV-cache en 8 bits : ~2× moins de VRAM pour le contexte, impact qualité négligeable |
| `OLLAMA_CONTEXT_LENGTH=16384` | plafond de contexte à 16k : assez pour un module de code complet, évite la mort par 128k sur un 12 Go |
| `OLLAMA_NUM_PARALLEL=1` / `OLLAMA_MAX_LOADED_MODELS=1` | une requête à la fois : pas de thrashing de poids entre modèles |
| `OLLAMA_KEEP_ALIVE` | garde le modèle chaud entre deux appels pour les agents bavards |

Tout est automatisé dans **`scripts/start-ollama-gpu.ps1`**.

### 3.3 Orchestration multi-agents OpenCode

- **`/swarm`** : commande personnalisée qui découpe un objectif en tickets, les
  route vers des sous-agents spécialisés et sérialise les écritures.
- **Sous-agents à rôle unique** (voir `agents/AGENTS.example.md`) :
  - `explorer` / `reviewer` : **lecture seule** (pas d'outil d'édition) ;
  - `coder` : écriture bornée aux fichiers qu'on lui assigne ;
  - `tester` : ne fait que lancer et lire les tests.
- **Revue de code obligatoire** : aucun commit sans verdict `APPROVED` d'un agent
  de revue (gate bloquant dans le script de synchronisation / CI).
- **Garde-fous de permissions** : `permission` dans `opencode.jsonc`
  (`bash: ask`, `edit: ask` hors périmètre), secrets lus par `{env:...}` et
  jamais en clair, quota quotidien d'appels, fixtures protégées.

## 4. Moteur de mémoire locale consultable (`brain`)

V1 d'une « mémoire » locale, sobre et en lecture seule : les notes Markdown
(coffre de type Obsidian) sont indexées dans **SQLite FTS5**, puis interrogées
en BM25 avec des **citations exactes** (`note > section (ligne X) : extrait`)
construites en Python pur — aucun LLM n'invente de lien. Bibliothèque standard
uniquement (`sqlite3`, `pathlib`, `hashlib`, `urllib.request`) : rien à installer.

### 4.1 Pourquoi 100 % CPU et bibliothèque standard

Le choix est délibéré : la recherche documentaire n'a **pas besoin de GPU**.

- **Rapidité** : FTS5 est un index inversé natif de SQLite — une requête
  BM25 sur des milliers de sections se paie en **quelques millisecondes**
  sur un simple CPU portable, là où un index vectoriel exigerait un modèle
  d'embeddings et un runtime dédié ;
- **Portabilité** : tout tient dans la bibliothèque standard Python
  (`sqlite3` embarque FTS5) — le moteur fonctionne tel quel sur n'importe
  quelle machine, sans dépendance à installer ni à mettre à jour ;
- **Fonctionnel GPU éteint** : la tour GPU peut être dormante, `index`,
  `search` et `eval` tournent quand même ; seul `ask` (synthèse Ollama)
  dépend du GPU, et il retombe proprement sur les extraits locaux.

Les réglages de qualité sont tous classiques et déterministes : BM25
pondéré par colonne (titre ×5, corps ×1), passe ``AND`` prioritaire puis
repli ``OR``, filtrage des mots vides français, pondération d'autorité
(`--boost-prefix` / `--demote-prefix` / `--live-only`) et extrait centré
sur le terme le plus rare de la section.

### 4.2 Benchmark réel (anonymisé), avant / après le correctif `48b6826`

Le correctif `48b6826` a aligné la tokenisation des requêtes sur celle de
FTS5 (`B2B`, `F12`, `Q8` restent des tokens uniques), refondu le
chunking (1 200 caractères aux frontières de ligne/mot, `line_start`
réels, chevauchement 150) et fait passer le filtre `--live-only` en SQL
avant le `LIMIT`.

| Mesure | Avant `48b6826` | Après `48b6826` |
|---|---|---|
| 10 questions réelles du coffre (Recall@3, anonymisées) | 6/10 | **8/10** |
| Coffre de démo `examples/demo_vault` (Recall@3) | — | **10/10** |
| Tests unitaires `tests/test_brain.py` | — | **44 verts** |

**Deux limites lexicales documentées et assumées** (aucun bug restant
derrière) :

1. **Barrière FR↔EN** : une question formulée en français ne retrouve pas
   une note dont le seul vocabulaire pertinent est un message d'erreur
   technique anglais — pas de couche de traduction dans un moteur lexical ;
2. **Questions d'état en temps réel** (focus actif, SHA de `HEAD`, statut
   de preuve des tests) : BM25 indexe le passé écrit, pas l'instant présent.
   Ces questions sont traitées **déterministement** par le script d'état
   dédié (`status_view.py` → `COCKPIT_LIVE.md`), pas par une recherche
   approximative — d'où `--live-only` qui ne laisse remonter que les notes
   « vivantes ».

**Évolution volontairement laissée de côté à ce stade** : un
mini-dictionnaire de synonymes FR↔EN branché sur la tokenisation, ou un
index vectoriel local multilingue (embeddings) fusionné avec BM25 par
**RRF** et repli BM25 pur. Ni l'un ni l'autre ne sont nécessaires tant
que le Recall@3 du coffre réel est jugé suffisant et que les deux limites
ci-dessus sont couvertes ailleurs.

```powershell
# ── Indexation incrémentale (SHA-256 ; suppressions/renommages purgés) ───────
python -m brain index --vault "C:\chemin\vers\le-coffre" --db brain.db `
    --allow 00-Cockpit 01-Projets 02-BTS-SIO

# ── Exclure des dossiers (notes déjà indexées qui correspondent = purgées) ───
python -m brain index --vault "C:\chemin\vers\le-coffre" --db brain.db `
    --exclude tests examples/demo_vault "*/examples/demo_vault"

# ── Recherche : résultats sourcés en premier, requête dégonflée sans erreur ──
python -m brain search "KV-cache VRAM" --vault "C:\chemin\vers\le-coffre" --db brain.db --top 5

# ── Autorité : notes vivantes devant, archives en bas (mais retrouvées) ───────
python -m brain search "déploiement" --vault "C:\chemin\vers\le-coffre" --db brain.db `
    --boost-prefix 00-Cockpit/ --boost-prefix compass/ --demote-prefix archives/

# ── État courant : seuls les chemins boostés (« vivants ») remontent ─────────
python -m brain ask "quel est mon focus actif ?" --vault "C:\chemin\vers\le-coffre" --db brain.db --live-only

# ── Question : synthèse via Ollama local, sinon extraits locaux ──────────────
python -m brain ask "combien de VRAM occupe le 14B ?" --vault "C:\chemin\vers\le-coffre" --db brain.db `
    --model qwen2.5-coder:14b --ollama-url http://127.0.0.1:11434

# ── Benchmark Recall@3 sur le coffre de démo (objectif >= 8/10) ──────────────
python -m brain eval --vault examples/demo_vault --questions examples/eval_questions.json
```

Garanties de la V1 :

- **lecture seule** : le coffre n'est jamais écrit, seul `brain.db` (ignoré par
  git) est modifié ;
- **allowlist stricte** : seuls les dossiers passés à `--allow` sont indexés ;
  `.obsidian`, `.git`, `.venv` et `node_modules` sont toujours exclus ;
- **`--exclude`** : motifs de dossiers ou sous-chemins (`tests`,
  `examples/demo_vault`, `*/examples/demo_vault`) comparés aux chemins
  relatifs normalisés en `/` ; une note déjà indexée qui correspond est
  purgée de SQLite/FTS5 (comptée dans `removed`) ;
- **recherche en 2 passes** : mots vides français retirés des questions
  longues, passe ``AND`` prioritaire (tous les termes présents) complétée
  par une passe ``OR`` seulement si elle est trop maigre — les hits ``AND``
  restent devant ; résultats dédupliqués par `(note, section)` — le
  meilleur score BM25 est conservé — et citations revérifiées sur disque ;
- **BM25 pondéré par colonne** : `bm25(chunks_fts, 5.0, 1.0)` — une
  correspondance dans le **titre** de la section compte cinq fois plus que
  dans le corps : une section dont le titre porte les termes remonte
  nettement devant une section longue qui n'en contient qu'un dans son
  texte ;
- **fichiers très longs couverts** : les sections situées en fin de fichier
  Markdown de plus de 1 700 lignes sont indexées, retrouvées et vérifiées
  sur disque (test de non-régression dédié) ;
- **autorité configurable** : `--boost-prefix` / `--demote-prefix`
  (répétables) bonusent ou dégradent le classement selon des préfixes de
  chemins purement génériques (défauts : boost `00-Cockpit/`, `compass/`,
  `COCKPIT_LIVE` ; malus `archives/`, `archive/`, `NUIT/`, `FINALISATION/`,
  `RAPPORT_`) — un résultat dégradé reste trouvé s'il n'y a rien de mieux ;
  `--live-only` ne renvoie que les chemins boostés (questions d'état
  courant) ;
- **extraits centrés** : l'extrait est centré sur le terme de requête le
  plus rare de la section (fréquence documentaire corpus), pas sur le
  premier mot générique venu ;
- **aucun repli cloud** : si Ollama est injoignable ou dépasse le timeout de
  3 s, `ask` affiche proprement `[Ollama indisponible — extraits locaux
  uniquement]` suivi des passages trouvés ;
- **rien de personnel dans le dépôt** : chemins et endpoints passent uniquement
  par arguments CLI ou variables d'environnement (`BRAIN_VAULT_PATH`,
  `BRAIN_DB_PATH`, `OLLAMA_HOST`).

Tests (le runner `pytest` reste le seul outil à installer) :

```powershell
python -m pip install pytest
python -m pytest tests/test_brain.py -q
```

## 5. Démarrage rapide en 3 étapes

```powershell
# ── Étape 1 : sur le serveur GPU — démarrer Ollama optimisé VRAM ────────────
.\scripts\start-ollama-gpu.ps1
ollama pull qwen2.5-coder:14b
ollama pull qwen3:8b

# ── Étape 2 : depuis le portable — vérifier le cluster ──────────────────────
python scripts/check_cluster.py                                  # serveur local
python scripts/check_cluster.py --url http://100.x.y.z:11434/v1  # via Tailscale

# ── Étape 3 : brancher OpenCode ─────────────────────────────────────────────
# copier config/opencode.example.jsonc vers ~/.config/opencode/opencode.jsonc,
# renseigner baseURL / modèles, puis :
$env:LLM_GATEWAY_API_KEY = "remplacer-par-votre-cle"
```

## 6. Structure du dépôt

```text
hybrid-ai-homelab/
├── README.md                      ← ce fichier
├── LICENSE                        ← MIT
├── .gitignore
├── brain.py                       ← relais : `python -m brain` depuis la racine
├── src/brain/
│   ├── indexer.py                 ← index incrémental SQLite FTS5 (SHA-256, allowlist)
│   ├── search.py                  ← BM25 2 passes (AND→OR), titre ×5 + citations vérifiées (Python pur)
│   ├── cli.py                     ← CLI lecture seule : index / search / ask / eval
│   └── __main__.py                ← point d'entrée `python -m brain`
├── examples/
│   ├── demo_vault/                ← 5 notes techniques fictives (démo testable)
│   └── eval_questions.json        ← 10 questions — benchmark Recall@3
├── tests/
│   └── test_brain.py              ← indexation, allowlist, 2 passes, titre ×5, boost/demote, fichiers > 1 700 lignes, repli, eval
├── config/
│   └── opencode.example.jsonc     ← config OpenCode commentée (2 providers + capacités)
├── agents/
│   ├── README.md                  ← comment adapter le modèle d'instructions
│   └── AGENTS.example.md          ← garde-fous : lecture/écriture, tests, boucle de revue
└── scripts/
    ├── start-ollama-gpu.ps1       ← env vars VRAM/KV-cache + ollama serve
    └── check_cluster.py           ← sonde /v1/models + latence (stdlib uniquement)
```

## 7. Licence

MIT — voir `LICENSE`.
