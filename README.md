# infinitetalk

Image de la machine GPU qui fabrique les vidéos d'avatar (ComfyUI + Wan 2.1 InfiniteTalk) pour FLOPPYX.
Cartes visées : Blackwell (RTX 5090, RTX PRO), architecture CUDA 12.0.

Image : `ghcr.io/leolalui3423/infinitetalk-comfy:latest`, construite par `.github/workflows/build-image.yml`.

**Aucun secret dans ce dépôt ni dans l'image** : tout arrive par variables d'environnement.

| Variable | Rôle |
|---|---|
| `IT_SERVER_URL` | adresse du serveur FLOPPYX |
| `IT_WORKER_SECRET` | secret partagé avec le serveur (`Authorization: Bearer`) |
| `IT_MACHINE_ID` | identifiant de la machine chez le loueur de GPU |
| `HF_TOKEN` | facultatif : jeton Hugging Face |

- `scripts/setup-prod.sh` : environnement (idempotent), 7 modèles (33 Go, jamais dans l'image), ComfyUI sur 127.0.0.1:8188.
- `scripts/boot.sh` : point d'entrée ; journaux servis sur le port 8189 (dossier `/workspace/logs` uniquement) ;
  si ComfyUI ne démarre pas, la machine demande son arrêt au serveur (`POST /api/gpu/arret`).
