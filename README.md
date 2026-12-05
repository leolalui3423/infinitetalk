# infinitetalk

Image de la machine GPU qui fabrique les vidéos d'avatar (ComfyUI + Wan 2.1 InfiniteTalk) pour FLOPPYX.
Cartes visées : Blackwell (RTX 5090, RTX PRO), architecture CUDA 12.0.

Image : `ghcr.io/leolalui3423/infinitetalk-comfy:latest`, construite par `.github/workflows/build-image.yml`.

**Aucun secret dans ce dépôt ni dans l'image** : tout arrive par variables d'environnement.

| Variable | Rôle |
|---|---|
| `MASSCONTENT_BASE_URL` | adresse publique du serveur |
| `WORKER_SECRET` | le seul secret de la machine (en-tête `x-pipeline-secret`) |
| `RUNPOD_POD_ID` / `NOVITA_WORKER_NAME` | identifiant de la machine (RunPod / Novita) |
| `IDLE_EXIT_SECONDS`, `HEARTBEAT_SECONDS`, `POLL_EMPTY_SECONDS` | 600, 45, 10 par défaut |
| `HF_TOKEN` | facultatif : jeton Hugging Face |

Aucune clé RunPod ni identifiant AWS sur la machine : la vidéo est déposée sur une URL présignée.

- `scripts/setup-prod.sh` : environnement (idempotent), 7 modèles (33 Go, jamais dans l'image), ComfyUI sur 127.0.0.1:8188.
- `scripts/boot.sh` : point d'entrée ; journaux servis sur le port 8189 (dossier `/workspace/logs` uniquement) ;
  si ComfyUI ne démarre pas, la machine demande son arrêt au serveur (`POST /api/workers/runpod/terminate`).
- `scripts/worker.py` : boucle claim → génération → dépôt (PUT présigné) → complete ; contrat dans son en-tête.
- `scripts/generate.py` : graphe InfiniteTalk Single envoyé à ComfyUI (réglages fixes dans son en-tête).
- `tests/` : `python3 -m unittest discover -s tests` (lancés avant chaque construction de l'image).
