# Image de la machine GPU InfiniteTalk (ComfyUI + Wan 2.1 InfiniteTalk), pour cartes Blackwell (RTX 5090, RTX PRO).
# Aucun modèle ni secret dans l'image : les 33 Go de modèles sont téléchargés au démarrage (scripts/setup-prod.sh).

# --- Étage build : tout ce qui se compile (SageAttention a besoin de nvcc) -----------------------------
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel AS build
ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates build-essential \
    && rm -rf /var/lib/apt/lists/*
COPY scripts/setup-prod.sh /opt/infinitetalk/scripts/setup-prod.sh
ARG MAX_JOBS=4
RUN IT_ENV_ONLY=1 MAX_JOBS=${MAX_JOBS} bash /opt/infinitetalk/scripts/setup-prod.sh
# Vérification : sans ces deux bibliothèques, la construction échoue (jamais d'image cassée publiée).
RUN /workspace/venv/bin/python -c "import sageattention, hf_xet; print('sageattention et hf_xet OK')" \
    && /workspace/venv/bin/python -c "import transformers as t; assert int(t.__version__.split('.')[0]) < 5, t.__version__; print('transformers', t.__version__)"

# --- Étage final : runtime seul (plus léger) ---------------------------------------------------------
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime
ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1
LABEL org.opencontainers.image.source="https://github.com/leolalui3423/infinitetalk"
# gcc + libc6-dev : Triton (chargé par ComfyUI au démarrage) compile un petit module CUDA à la volée ; sans
# compilateur C, ComfyUI s'arrête (« Failed to find C compiler »).
RUN apt-get update && apt-get install -y --no-install-recommends \
      git ffmpeg aria2 wget curl ca-certificates libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /workspace /workspace
COPY scripts /opt/infinitetalk/scripts
# Vérification : si une bibliothèque système manque, la construction échoue ici.
RUN cc --version | head -1 \
    && /workspace/venv/bin/python -c "import cv2; print('cv2', cv2.__version__)" \
    && /workspace/venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
EXPOSE 8189
ENTRYPOINT ["bash", "/opt/infinitetalk/scripts/boot.sh"]
