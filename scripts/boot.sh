#!/usr/bin/env bash
# Point d'entrée de la machine GPU.
# 1. Petit serveur HTTP sur le port 8189 qui sert UNIQUEMENT /workspace/logs (suivi à distance).
# 2. setup-prod.sh (modèles + ComfyUI sur 127.0.0.1:8188).
# 3. Boucle du worker.
# Si ComfyUI ne démarre pas (ou si le worker s'arrête), la machine demande son arrêt au serveur : une
# machine GPU est payée à la minute, elle ne reste jamais allumée pour rien.
#
# Variables (aucun secret dans l'image) :
#   MASSCONTENT_BASE_URL  adresse publique du serveur
#   WORKER_SECRET         le seul secret de la machine (en-tête x-pipeline-secret)
#   RUNPOD_POD_ID ou NOVITA_WORKER_NAME : identifiant de la machine
#   HF_TOKEN              facultatif : jeton Hugging Face pour les téléchargements
set -uo pipefail

WS="${IT_WORKSPACE:-/workspace}"
LOGS="$WS/logs"
ICI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$LOGS"
exec > >(tee -a "$LOGS/boot.log") 2>&1

log() { printf '[boot %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

demander_arret() {
  local raison="$1"
  log "Demande d'arrêt de la machine : $raison"
  if [ -z "${MASSCONTENT_BASE_URL:-}" ] || [ -z "${WORKER_SECRET:-}" ]; then
    log "MASSCONTENT_BASE_URL ou WORKER_SECRET absent : impossible de prévenir le serveur"
  else
    local essai corps
    corps="$(RAISON="$raison" MACHINE="${RUNPOD_POD_ID:-${NOVITA_WORKER_NAME:-}}" python3 -c 'import json, os; print(json.dumps({"machineId": os.environ["MACHINE"], "reason": os.environ["RAISON"]}))')"
    for essai in 1 2 3 4 5; do
      if curl -fsS --max-time 20 -X POST "${MASSCONTENT_BASE_URL%/}/api/workers/runpod/terminate" \
          -H "x-pipeline-secret: ${WORKER_SECRET}" -H "Content-Type: application/json" -d "$corps" >/dev/null; then
        log "Serveur prévenu"
        break
      fi
      log "Serveur injoignable (essai ${essai}/5)"
      sleep $((essai * 10))
    done
  fi
  # On ne sort pas : un conteneur qui s'arrête serait relancé en boucle. On attend l'arrêt, journaux visibles.
  sleep infinity
}

# 1. Journaux servis sur 8189 (UNIQUEMENT ce dossier).
python3 -m http.server 8189 --bind 0.0.0.0 --directory "$LOGS" >/dev/null 2>&1 &
log "Journaux servis sur le port 8189"

# 2. Installation et démarrage de ComfyUI. Écrit DIRECTEMENT dans le fichier, sans tuyau vers tee : ComfyUI
#    reste allumé en arrière-plan, et un tuyau qu'il garderait ouvert ferait attendre boot.sh pour toujours.
if ! bash "$ICI/setup-prod.sh" >>"$LOGS/setup.log" 2>&1; then
  # La machine disparaît avec ses journaux : la cause part AVEC la demande d'arrêt (lignes utiles de setup.log, fin
  # de comfyui.log), rangée par le serveur dans la raison de clôture.
  indice="$( { grep -E "ÉCHEC|Error|error|Traceback|refus|denied|429|403|No space" "$LOGS/setup.log" 2>/dev/null | grep -v "MiB/s" | tail -n 4
               tail -n 6 "$LOGS/comfyui.log" 2>/dev/null; } | tr '\n' ' ' | tr -s ' ' | cut -c1-1500)"
  demander_arret "ComfyUI n'a pas démarré : ${indice:-aucun indice dans setup.log ni comfyui.log}"
fi

# 3. Boucle du worker. Code 0 = il a déjà demandé l'arrêt (aucun travail depuis IDLE_EXIT_SECONDS).
log "Lancement du worker"
"$WS/venv/bin/python" "$ICI/worker.py" >>"$LOGS/worker.log" 2>&1 </dev/null
code=$?
if [ "$code" = "0" ]; then
  log "Worker sorti après avoir demandé l'arrêt : en attente de l'arrêt"
  sleep infinity
fi
demander_arret "le worker s'est arrêté (code $code)"
