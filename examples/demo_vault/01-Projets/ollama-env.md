# Ollama — variables d'environnement GPU

Le budget VRAM se joue surtout sur le KV-cache, pas seulement sur les
poids. Ces variables sont posées par le script de démarrage du serveur.

## Variables retenues

| Variable | Effet |
|---|---|
| `OLLAMA_FLASH_ATTENTION=1` | attention flash : moins de mémoire intermédiaire, préfill plus rapide |
| `OLLAMA_KV_CACHE_TYPE=q8_0` | KV-cache en 8 bits : environ deux fois moins de VRAM pour le contexte |
| `OLLAMA_CONTEXT_LENGTH=16384` | plafond de contexte à 16k, évite l'explosion mémoire |
| `OLLAMA_NUM_PARALLEL=1` | une requête à la fois, pas de thrashing de poids |

## VRAM mesurée

Avec `qwen2.5-coder:14b` en Q4_K_M et le KV-cache q8_0, l'occupation
constatée tourne autour de 10,5 Go sur les 12 Go de la carte — la marge
sert au contexte, pas à un second modèle.
