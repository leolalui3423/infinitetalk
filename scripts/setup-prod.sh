#!/usr/bin/env bash
# Installation de la machine GPU InfiniteTalk (idempotent : tout ce qui est déjà là est sauté).
#
#   IT_ENV_ONLY=1  → seulement l'environnement (ComfyUI, venv, nœuds, SageAttention, huggingface_hub) :
#                    c'est ce que fait la construction de l'image Docker.
#   sinon          → environnement (s'il manque), puis les 7 modèles (33 Go, JAMAIS dans l'image),
#                    puis ComfyUI démarré sur 127.0.0.1:8188 (jamais exposé).
#
# Aucun secret ici : tout arrive par variables d'environnement (HF_TOKEN facultatif).
set -euo pipefail

WS="${IT_WORKSPACE:-/workspace}"
COMFY="$WS/ComfyUI"
VENV="$WS/venv"
PY="$VENV/bin/python"
LOGS="$WS/logs"
COMFY_PORT=8188
COMFY_DELAI_SEC="${IT_COMFY_DELAI_SEC:-600}"

log() { printf '[setup %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

# ---------------------------------------------------------------------------------------------------
# 1. Environnement
# ---------------------------------------------------------------------------------------------------
installer_environnement() {
  mkdir -p "$WS" "$LOGS"

  if [ -f "$COMFY/main.py" ]; then
    log "ComfyUI déjà là"
  else
    log "Installation de ComfyUI"
    git clone --depth 1 https://github.com/comfyanonymous/ComfyUI "$COMFY"
  fi

  if [ -x "$PY" ]; then
    log "venv déjà là"
  else
    log "Création du venv (--system-site-packages : le torch de l'image est réutilisé)"
    python -m venv --system-site-packages "$VENV"
    "$PY" -m pip install --no-cache-dir --upgrade pip wheel setuptools packaging ninja
  fi

  # Le torch de l'image ne doit JAMAIS être remplacé par une dépendance : on le fige.
  local contraintes="$WS/contraintes-torch.txt"
  "$PY" - > "$contraintes" <<'EOF'
import importlib.metadata as m
for p in ("torch", "torchvision", "torchaudio"):
    try:
        print(f"{p}=={m.version(p)}")
    except m.PackageNotFoundError:
        pass
EOF
  # transformers 5 ne rend plus les couches intermédiaires de wav2vec2 (hidden_states = None) : le nœud
  # MultiTalkWav2VecEmbeds d'InfiniteTalk tombe (« 'NoneType' object is not subscriptable »). On reste en 4.x.
  echo "transformers>=4.50.3,<5" >> "$contraintes"
  local pip=("$PY" -m pip install --no-cache-dir -c "$contraintes")

  if [ -f "$COMFY/.it-reqs-ok" ]; then
    log "Dépendances de ComfyUI déjà installées"
  else
    log "Dépendances de ComfyUI"
    "${pip[@]}" -r "$COMFY/requirements.txt"
    touch "$COMFY/.it-reqs-ok"
  fi

  # Les 4 nœuds, chacun avec ses dépendances.
  local noeuds=(
    "kijai/ComfyUI-WanVideoWrapper requirements.txt"
    "kijai/ComfyUI-KJNodes requirements.txt"
    "Kosinkadink/ComfyUI-VideoHelperSuite requirements.txt"
    "Fannovel16/ComfyUI-Frame-Interpolation requirements-no-cupy.txt"
  )
  local ligne depot fichier dossier
  for ligne in "${noeuds[@]}"; do
    read -r depot fichier <<<"$ligne"
    dossier="$COMFY/custom_nodes/${depot#*/}"
    if [ -f "$dossier/.it-ok" ]; then
      log "Nœud ${depot} déjà là"
      continue
    fi
    log "Nœud ${depot}"
    [ -d "$dossier/.git" ] || git clone --depth 1 "https://github.com/${depot}" "$dossier"
    "${pip[@]}" -r "$dossier/$fichier"
    touch "$dossier/.it-ok"
  done

  # opencv-python ET opencv-contrib-python arrivent par deux nœuds différents et s'écrasent l'un l'autre :
  # on réinstalle la version contrib (qui contient tout) pour un cv2 cohérent.
  if ! "$PY" -c "import cv2, cv2.ximgproc" 2>/dev/null; then
    log "Réparation d'OpenCV (version contrib)"
    local v
    v="$("$PY" -c 'import importlib.metadata as m; print(m.version("opencv-contrib-python"))' 2>/dev/null || true)"
    "${pip[@]}" --force-reinstall --no-deps "opencv-contrib-python${v:+==$v}"
  fi

  if "$PY" -c "import sageattention" 2>/dev/null; then
    log "SageAttention déjà là"
  else
    # SageAttention 2, compilée pour l'architecture 12.0 (Blackwell : RTX 5090, RTX PRO). Sans carte
    # graphique à la construction, TORCH_CUDA_ARCH_LIST fixe la cible (setup.py de thu-ml/SageAttention).
    log "Compilation de SageAttention 2 (architecture 12.0)"
    local src="$WS/.build/SageAttention"
    rm -rf "$src"
    git clone --depth 1 https://github.com/thu-ml/SageAttention "$src"
    (cd "$src" && TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS="${MAX_JOBS:-4}" EXT_PARALLEL="${EXT_PARALLEL:-1}" NVCC_APPEND_FLAGS="--threads 2" \
      "$PY" -m pip install --no-cache-dir --no-build-isolation -c "$contraintes" .)
    rm -rf "$WS/.build"
  fi

  if "$PY" -c "import huggingface_hub, hf_xet" 2>/dev/null && "$PY" - <<'EOF'
import huggingface_hub
from packaging.version import Version
raise SystemExit(0 if Version(huggingface_hub.__version__) >= Version("0.32") else 1)
EOF
  then
    log "huggingface_hub déjà là"
  else
    log "huggingface_hub (cli, hf_xet)"
    "${pip[@]}" "huggingface_hub[cli,hf_xet]>=0.32"
  fi
}

# ---------------------------------------------------------------------------------------------------
# 2. Modèles (jamais dans l'image)
# ---------------------------------------------------------------------------------------------------
GO=$((1000 * 1000 * 1000))
MO=$((1000 * 1000))

# « Présent » = pas de .aria2 à côté (téléchargement fini) ET taille au-dessus du plancher : aria2c
# réserve la taille finale dès le début, la taille seule ne prouve donc rien.
present() {
  local f="$1" plancher="$2"
  [ -f "$f" ] && [ ! -e "$f.aria2" ] && [ "$(stat -c %s "$f")" -ge "$plancher" ]
}

telecharger() {
  local depot="$1" chemin="$2" dossier="$3" plancher="$4"
  local nom f url
  nom="$(basename "$chemin")"
  f="$COMFY/models/$dossier/$nom"
  if present "$f" "$plancher"; then
    log "Modèle déjà là : $dossier/$nom"
    return 0
  fi
  mkdir -p "$(dirname "$f")"
  url="https://huggingface.co/${depot}/resolve/main/${chemin}"
  log "Téléchargement : $depot/$chemin"
  local entete=()
  [ -n "${HF_TOKEN:-}" ] && entete=(--header="Authorization: Bearer ${HF_TOKEN}")
  if aria2c -x16 -s16 -c --console-log-level=warn --summary-interval=60 --auto-file-renaming=false \
      "${entete[@]}" -d "$(dirname "$f")" -o "$nom" "$url" && present "$f" "$plancher"; then
    return 0
  fi

  log "aria2c a échoué : repli sur huggingface_hub"
  local tmp="$WS/.hf-tmp"
  rm -f "$f" "$f.aria2"
  mkdir -p "$tmp"
  IT_DEPOT="$depot" IT_CHEMIN="$chemin" IT_TMP="$tmp" "$PY" - <<'EOF'
import os
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id=os.environ["IT_DEPOT"], filename=os.environ["IT_CHEMIN"], local_dir=os.environ["IT_TMP"], token=os.environ.get("HF_TOKEN") or None)
EOF
  mv -f "$tmp/$chemin" "$f"
  rm -rf "$tmp"
  if ! present "$f" "$plancher"; then
    log "ÉCHEC : $dossier/$nom absent ou trop petit après les deux essais"
    return 1
  fi
}

telecharger_modeles() {
  telecharger Kijai/WanVideo_comfy_fp8_scaled I2V/Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors diffusion_models $((14 * GO))
  telecharger Kijai/WanVideo_comfy_fp8_scaled InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors diffusion_models/InfiniteTalk $((1 * GO))
  telecharger Kijai/wav2vec2_safetensors wav2vec2-chinese-base_fp16.safetensors wav2vec2 $((100 * MO))
  telecharger Kijai/WanVideo_comfy umt5-xxl-enc-bf16.safetensors text_encoders $((5 * GO))
  telecharger Kijai/WanVideo_comfy Wan2_1_VAE_bf16.safetensors vae $((100 * MO))
  telecharger Comfy-Org/Wan_2.1_ComfyUI_repackaged split_files/clip_vision/clip_vision_h.safetensors clip_vision $((1 * GO))
  telecharger Kijai/WanVideo_comfy Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors loras $((100 * MO))
}

# ---------------------------------------------------------------------------------------------------
# 3. ComfyUI sur 127.0.0.1:8188 (jamais exposé)
# ---------------------------------------------------------------------------------------------------
comfy_repond() { curl -fsS --max-time 5 "http://127.0.0.1:${COMFY_PORT}/system_stats" >/dev/null 2>&1; }

demarrer_comfyui() {
  if comfy_repond; then
    log "ComfyUI répond déjà"
    return 0
  fi
  log "Démarrage de ComfyUI sur 127.0.0.1:${COMFY_PORT}"
  # Détaché pour de bon (setsid, entrée vide, sorties dans son fichier) : il ne garde aucun descripteur du script.
  (cd "$COMFY" && setsid nohup "$PY" main.py --listen 127.0.0.1 --port "$COMFY_PORT" </dev/null >>"$LOGS/comfyui.log" 2>&1 & echo $! >"$WS/comfyui.pid")
  local pid debut
  pid="$(cat "$WS/comfyui.pid")"
  debut=$(date +%s)
  until comfy_repond; do
    if ! kill -0 "$pid" 2>/dev/null; then
      log "ÉCHEC : ComfyUI s'est arrêté (voir logs/comfyui.log)"
      return 1
    fi
    if [ $(($(date +%s) - debut)) -ge "$COMFY_DELAI_SEC" ]; then
      log "ÉCHEC : ComfyUI ne répond pas après ${COMFY_DELAI_SEC} s"
      return 1
    fi
    sleep 3
  done
  log "ComfyUI prêt"
}

installer_environnement
if [ "${IT_ENV_ONLY:-0}" = "1" ]; then
  log "Environnement prêt (IT_ENV_ONLY=1 : ni modèles ni démarrage)"
  exit 0
fi
telecharger_modeles
demarrer_comfyui
