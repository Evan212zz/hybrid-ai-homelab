# Pipeline de revue de code

Aucun commit ne part sans un verdict `APPROVED` d'un agent de revue :
la boucle est bloquante, volontairement.

## Étapes

1. `explorer` cartographie les fichiers touchés (lecture seule) ;
2. `coder` applique les correctifs, borné aux fichiers assignés ;
3. `tester` lance la suite et ne fait que lire les sorties ;
4. `reviewer` rend le verdict `APPROVED` ou `REJECTED`.

## Preflight

Chaque campagne de tests démarre par un passage `--preflight` : vérification
rapide que l'environnement (base, coffre, endpoint local) est joignable
avant de lancer la suite complète. Un échec au preflight arrête tout.

## Portes de garde

Les fixtures de test sont protégées en écriture, et les permissions de
l'agent (`edit: ask` hors périmètre) bloquent toute dérive silencieuse.
