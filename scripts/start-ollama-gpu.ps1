#Requires -Version 5.1
<#
.SYNOPSIS
    Demarre Ollama avec les variables d'environnement d'optimisation
    VRAM / KV-cache pour un GPU 12 Go (RTX 3060).

.DESCRIPTION
    - OLLAMA_FLASH_ATTENTION=1      : attention flash, moins de memoire intermediaire
    - OLLAMA_KV_CACHE_TYPE=q8_0     : KV-cache quantifie en 8 bits (~2x moins de VRAM)
    - OLLAMA_CONTEXT_LENGTH=16384   : plafond de contexte 16k (budget 12 Go)
    - OLLAMA_NUM_PARALLEL=1         : une requete a la fois (pas de thrashing)
    - OLLAMA_MAX_LOADED_MODELS=1    : un seul modele resident en VRAM
    - OLLAMA_KEEP_ALIVE             : garde le modele chaud entre les appels agents

.PARAMETER Port
    Port d'ecoute d'Ollama (defaut 11434).

.PARAMETER ContextLength
    Taille de contexte par defaut des modeles (defaut 16384).

.PARAMETER KeepAlive
    Duree de chaleur du modele, ex. "10m", "30m", "-1" = infini (defaut "15m").

.PARAMETER Expose
    Expose l'API hors de localhost (necessaire si Ollama tourne sur une autre
    machine). Sans ce switch, l'ecoute reste 127.0.0.1 : preferez un acces via
    le tunnel Tailscale (100.x.y.z) plutot qu'une exposition 0.0.0.0.

.EXAMPLE
    .\scripts\start-ollama-gpu.ps1
    .\scripts\start-ollama-gpu.ps1 -ContextLength 8192 -KeepAlive 30m
#>
[CmdletBinding()]
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 11434,

    [ValidateRange(2048, 32768)]
    [int]$ContextLength = 16384,

    [string]$KeepAlive = "15m",

    [switch]$Expose
)

$ErrorActionPreference = "Stop"

# --- Variables d'optimisation VRAM / KV-cache -------------------------------
$env:OLLAMA_FLASH_ATTENTION   = "1"
$env:OLLAMA_KV_CACHE_TYPE     = "q8_0"
$env:OLLAMA_CONTEXT_LENGTH    = "$ContextLength"
$env:OLLAMA_NUM_PARALLEL      = "1"
$env:OLLAMA_MAX_LOADED_MODELS = "1"
$env:OLLAMA_KEEP_ALIVE        = $KeepAlive

# --- Ecoute reseau -----------------------------------------------------------
if ($Expose) {
    # Utile uniquement derriere un tunnel (Tailscale/WireGuard) ou un firewall.
    $env:OLLAMA_HOST = "0.0.0.0:$Port"
    Write-Warning "OLLAMA_HOST expose l'API sur toutes les interfaces. Ne l'utilisez que derriere Tailscale/WireGuard ou un firewall."
}
else {
    $env:OLLAMA_HOST = "127.0.0.1:$Port"
}

# --- Controle prealable ------------------------------------------------------
$ollama = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $ollama) {
    Write-Error "La commande 'ollama' est introuvable. Installez Ollama (https://ollama.com) puis relancez ce script."
}

Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host " Ollama (GPU 12 Go - RTX 3060) - configuration active :"        -ForegroundColor Cyan
Write-Host "   OLLAMA_FLASH_ATTENTION   = $($env:OLLAMA_FLASH_ATTENTION)"
Write-Host "   OLLAMA_KV_CACHE_TYPE     = $($env:OLLAMA_KV_CACHE_TYPE)"
Write-Host "   OLLAMA_CONTEXT_LENGTH    = $($env:OLLAMA_CONTEXT_LENGTH)"
Write-Host "   OLLAMA_NUM_PARALLEL      = $($env:OLLAMA_NUM_PARALLEL)"
Write-Host "   OLLAMA_MAX_LOADED_MODELS = $($env:OLLAMA_MAX_LOADED_MODELS)"
Write-Host "   OLLAMA_KEEP_ALIVE        = $($env:OLLAMA_KEEP_ALIVE)"
Write-Host "   OLLAMA_HOST              = $($env:OLLAMA_HOST)"
Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host "Sonde depuis un autre poste : python scripts/check_cluster.py --url http://100.x.y.z:$Port/v1"

# --- Demarrage (bloque le terminal, Ctrl+C pour arreter) ---------------------
& ollama serve
