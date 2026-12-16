# Dépannage réseau du labo

Notes de terrain sur les pannes observées entre la tour, le portable et
la box Internet.

## Code HTTP 524

Le gateway cloud renvoie parfois un **524** (origine : timeout du passerelle
devant l'application d'origine). Le serveur local, lui, ne renvoie jamais
de 524 : un échec local se manifeste par une connexion refusée ou un
timeout côté client.

## Latence locale vs tunnel

Sur le LAN, la réponse d'Ollama arrive en moins de 5 ms hors génération ;
via l'overlay, la boucle réseau ajoute quelques millisecondes à peine.
Si la latence explose, suspecter le Wi-Fi du portable avant le chiffrement.

## DNS qui traîne

Un résolveur lent fait paraître le réseau coupable : `nslookup` en 2 s alors
que le ping passe en 1 ms. Solution tenue dans le labo : résolveur local
sur la tour, DNS de la box en secours.
