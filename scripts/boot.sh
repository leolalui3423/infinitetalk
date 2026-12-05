#!/usr/bin/env bash
# Point d'entrée de la machine GPU.
# 1. Petit serveur HTTP sur le port 8189 qui sert UNIQUEMENT /workspace/logs (suivi à distance).
# 2. setup-prod.sh (modèles + ComfyUI sur 127.0.0.1:8188).
# 3. Boucle du worker.
# Si ComfyUI ne démarre pas (ou si le worker s'arrête), la machine demande son arrêt au serveur : une
# machine GPU est payée à la minute, elle ne reste jamais allumée pour rien.
#
# Variables (aucun secret dans l'image) :
#   IT_SERVER_URL     adresse du serveur FLOPPYX (ex. https://horusglobalticket.com)
#   IT_WORKER_SECRET  secret partagé avec le serveur (en-tête Authorization: Bearer)
#   IT_MACHINE_ID     identifiant de cette machine chez le loueur de GPU
#   HF_TOKEN          facultatif : jeton Hugging Face pour les téléchargements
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
  if [ -z "${IT_SERVER_URL:-}" ] || [ -z "${IT_WORKER_SECRET:-}" ]; then
    log "IT_SERVER_URL ou IT_WORKER_SECRET absent : impossible de prévenir le serveur"
  else
    local essai corps
    corps="$(RAISON="$raison" MACHINE="${IT_MACHINE_ID:-}" python3 -c 'import json, os; print(json.dumps({"machineId": os.environ["MACHINE"], "raison": os.environ["RAISON"]}))')"
    for essai in 1 2 3 4 5; do
      if curl -fsS --max-time 20 -X POST "${IT_SERVER_URL%/}/api/gpu/arret" \
          -H "Authorization: Bearer ${IT_WORKER_SECRET}" -H "Content-Type: application/json" -d "$corps" >/dev/null; then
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

# 2. Installation et démarrage de ComfyUI.
if ! bash "$ICI/setup-prod.sh" 2>&1 | tee -a "$LOGS/setup.log"; then
  demander_arret "ComfyUI n'a pas démarré (voir setup.log et comfyui.log)"
fi

# 3. Boucle du worker.
WORKER="${IT_WORKER_CMD:-$WS/venv/bin/python /opt/infinitetalk/worker/worker.py}"
log "Lancement du worker : $WORKER"
$WORKER 2>&1 | tee -a "$LOGS/worker.log"
demander_arret "le worker s'est arrêté (code ${PIPESTATUS[0]})"
