# Tailscale — réseau privé entre mes machines

Tailscale monte un réseau maillé privé (WireGuard) entre la tour GPU et le
poste portable. Rien n'est ouvert sur Internet : les deux machines se
voient via une adresse de l'overlay `100.x.y.z`.

## Adresse overlay

Le portable joint la tour sur `http://100.x.y.z:11434/v1`. L'adresse
Tailscale change rarement ; si elle change, `tailscale ip -4` redonne la
valeur courante.

## Piste de dépannage

Si le handshake échoue, vérifier d'abord le plan d'adressage : un
conflit d'adresses entre le LAN (`192.168.x.y/24`) et l'overlay casse le
routage. `tailscale status` affiche l'état du pair et l'adresse directe.

## Commandes utiles

```powershell
tailscale up        # se connecter au réseau maillé
tailscale status    # pairs connectés et adresses directes
tailscale ping hote # tester la liaison chiffrée
```
