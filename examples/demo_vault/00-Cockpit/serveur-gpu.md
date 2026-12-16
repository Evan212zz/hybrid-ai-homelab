# Serveur GPU — RTX 3060

Tour fixe du labo, restée à la maison : la **RTX 3060 (12 Go de VRAM)** sert
les modèles quantifiés via Ollama. C'est la machine qui fait toute
l'inférence du cluster.

## Emplacement et rôle

La tour tourne sous Windows avec Ollama en écoute sur le port 11434.
Aucun port n'est exposé sur Internet : y accèdent uniquement les machines
du réseau local et le poste portable via le tunnel Tailscale.

## Budget mémoire

Règle empirique du labo : **Q4_K_M par défaut**, jamais Q8_0 sur un 14B —
les poids dépassent alors les 12 Go une fois le KV-cache ajouté.
