#!/usr/bin/env python3
"""Boucle du worker de la machine GPU : réclame un travail au serveur, le fabrique (generate.py), dépose le MP4.

Variables reçues (aucune autre) :
  MASSCONTENT_BASE_URL  adresse publique du serveur
  WORKER_SECRET         le SEUL secret de la machine (en-tête x-pipeline-secret)
  IDLE_EXIT_SECONDS     sans travail depuis ce délai : la machine demande son arrêt et le worker sort (600)
  HEARTBEAT_SECONDS     intervalle des nouvelles pendant une génération (45)
  POLL_EMPTY_SECONDS    attente après une réponse vide (10)
  RUNPOD_POD_ID (RunPod) ou NOVITA_WORKER_NAME (Novita) : identifiant de la machine
Aucune clé RunPod ni identifiant AWS n'est utilisé (ni transmis aux sous-processus) : le dépôt passe par une URL
présignée fournie avec le travail.

Contrat avec le serveur (POST, JSON, en-tête x-pipeline-secret) :
  /api/workers/runpod/claim     { machineId, freeMemoryBytes, freeVramBytes }
        -> 204 / corps vide / {} : rien à faire
        -> { jobId, imageUrl, audioUrl, uploadUrl, width, height }  (uploadUrl : PUT, Content-Type video/mp4)
  /api/workers/runpod/progress  { jobId, machineId, framesDone, framesTotal, framesPerMinute, logTail }
  /api/workers/runpod/complete  { jobId, machineId, ok, durationMs, videoDurationSec | error }
  /api/workers/runpod/terminate { machineId, reason }
"""
from __future__ import annotations

import collections
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import zlib

ICI = os.path.dirname(os.path.abspath(__file__))
WS = os.environ.get("IT_WORKSPACE", "/workspace")
COMFY = os.environ.get("IT_COMFY_URL", "http://127.0.0.1:8188")

DELAI_SOUS_PROCESSUS_SEC = 7200  # > 5 400 s d'attente de ComfyUI dans generate.py
DEPOT_ESSAIS = 4
DEPOT_BUDGET_SEC = 960
DEPOT_ATTENTES_SEC = (30, 60, 120)
DEPOT_DELAI_ESSAI_SEC = 180

# Variables qui n'ont rien à faire sur la machine : jamais lues, jamais transmises.
VARIABLES_INTERDITES = ("RUNPOD_API_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")


def dire(message: str) -> None:
    print(f"[worker {time.strftime('%H:%M:%S', time.gmtime())}] {message}", flush=True)


# ------------------------------------------------------------------------------------------------------
# Fonctions pures (testées dans tests/)
# ------------------------------------------------------------------------------------------------------
def rejouable(code_http: int | None, code_curl: int) -> bool:
    """Un dépôt raté se rejoue sur erreur réseau, 408, 429 ou 5xx ; jamais sur un refus net (autre 4xx)."""
    if code_curl != 0 and not code_http:
        return True  # pas de réponse : coupure, délai, DNS
    if code_http is None:
        return True
    return code_http in (408, 429) or 500 <= code_http <= 599


def deposer(fichier: str, url: str, executer=subprocess.run, dormir=time.sleep, horloge=time.monotonic) -> None:
    """PUT du MP4 sur l'URL présignée par curl : 4 essais au plus, 960 s en tout au plus."""
    debut = horloge()
    dernier = ""
    for essai in range(1, DEPOT_ESSAIS + 1):
        reste = DEPOT_BUDGET_SEC - (horloge() - debut)
        if reste <= 5:
            break
        r = executer(
            ["curl", "-sS", "-o", "/dev/null", "-w", "%{http_code}", "--max-time", str(int(min(DEPOT_DELAI_ESSAI_SEC, reste))),
             "-X", "PUT", "-H", "Content-Type: video/mp4", "-T", fichier, url],
            capture_output=True, text=True,
        )
        texte = (r.stdout or "").strip()
        code = int(texte) if texte.isdigit() and texte != "000" else None
        if r.returncode == 0 and code is not None and 200 <= code <= 299:
            return
        dernier = f"HTTP {code}" if code else f"curl {r.returncode} {(r.stderr or '').strip()[:200]}"
        if not rejouable(code, r.returncode):
            raise RuntimeError(f"dépôt refusé ({dernier}) : pas de nouvel essai")
        if essai < DEPOT_ESSAIS:
            attente = DEPOT_ATTENTES_SEC[essai - 1]
            if horloge() - debut + attente >= DEPOT_BUDGET_SEC:
                break
            dire(f"dépôt raté ({dernier}), essai {essai}/{DEPOT_ESSAIS} : nouvel essai dans {attente} s")
            dormir(attente)
    raise RuntimeError(f"dépôt impossible après {DEPOT_ESSAIS} essais ou {DEPOT_BUDGET_SEC} s ({dernier})")


RE_PROGRESSION = re.compile(r"gen PROGRESSION images=(\d+)/(\d+)")


class Suivi:
    """Ce que generate.py raconte : 50 dernières lignes, images faites / total, rythme."""

    def __init__(self, horloge=time.monotonic):
        self.lignes: collections.deque[str] = collections.deque(maxlen=50)
        self.faites = 0
        self.total = 0
        self.horloge = horloge
        self.debut = horloge()
        self.verrou = threading.Lock()

    def ligne(self, texte: str) -> None:
        with self.verrou:
            self.lignes.append(texte.rstrip("\n"))
            m = RE_PROGRESSION.search(texte)
            if m:
                self.faites, self.total = int(m.group(1)), int(m.group(2))

    def etat(self) -> dict:
        with self.verrou:
            minutes = max(1e-9, (self.horloge() - self.debut) / 60)
            return {"framesDone": self.faites, "framesTotal": self.total, "framesPerMinute": round(self.faites / minutes, 1),
                    "logTail": "\n".join(self.lignes)}


def reponse_vide(texte: str) -> bool:
    t = texte.strip()
    return t in ("", "{}", "null")


# ------------------------------------------------------------------------------------------------------
# Machine et serveur
# ------------------------------------------------------------------------------------------------------
class Config:
    def __init__(self, env=os.environ):
        self.base = env.get("MASSCONTENT_BASE_URL", "").rstrip("/")
        self.secret = env.get("WORKER_SECRET", "")
        self.idle = float(env.get("IDLE_EXIT_SECONDS", "600"))
        self.heartbeat = float(env.get("HEARTBEAT_SECONDS", "45"))
        self.poll_vide = float(env.get("POLL_EMPTY_SECONDS", "10"))
        self.machine = env.get("RUNPOD_POD_ID") or env.get("NOVITA_WORKER_NAME") or ""
        if not self.base or not self.secret or not self.machine:
            raise SystemExit("MASSCONTENT_BASE_URL, WORKER_SECRET et l'identifiant de la machine (RUNPOD_POD_ID ou NOVITA_WORKER_NAME) sont obligatoires")


def appeler(cfg: Config, chemin: str, corps: dict, delai: float = 30) -> str:
    req = urllib.request.Request(cfg.base + chemin, data=json.dumps(corps).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "x-pipeline-secret": cfg.secret})
    with urllib.request.urlopen(req, timeout=delai) as r:
        return r.read().decode()


def memoire_libre() -> tuple[int, int]:
    ram = 0
    try:
        with open("/proc/meminfo") as f:
            for ligne in f:
                if ligne.startswith("MemAvailable:"):
                    ram = int(ligne.split()[1]) * 1024
    except OSError:
        pass
    vram = 0
    try:
        sortie = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        vram = int(float(sortie.stdout.strip().splitlines()[0])) * 1024 * 1024
    except Exception:
        pass
    return ram, vram


def telecharger(url: str, cible: str) -> None:
    with urllib.request.urlopen(url, timeout=300) as r, open(cible, "wb") as f:
        shutil.copyfileobj(r, f)


def duree_mp4(chemin: str) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", chemin],
                       capture_output=True, text=True, timeout=60, check=True)
    return float(r.stdout.strip())


def liberer_comfy() -> None:
    """Après CHAQUE travail : modèles déchargés et mémoire rendue."""
    try:
        req = urllib.request.Request(COMFY + "/free", data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
                                     method="POST", headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=30).read()
    except Exception as e:
        dire(f"/free de ComfyUI impossible : {e}")


def env_sous_processus() -> dict:
    env = dict(os.environ)
    for v in VARIABLES_INTERDITES + ("WORKER_SECRET",):
        env.pop(v, None)
    return env


def generer(cfg: Config, travail: dict, dossier: str, suivi: Suivi) -> str:
    image = os.path.join(dossier, "image" + (os.path.splitext(travail["imageUrl"].split("?")[0])[1] or ".png"))
    audio = os.path.join(dossier, "voix" + (os.path.splitext(travail["audioUrl"].split("?")[0])[1] or ".mp3"))
    sortie = os.path.join(dossier, "video.mp4")
    telecharger(travail["imageUrl"], image)
    telecharger(travail["audioUrl"], audio)
    graine = zlib.crc32(str(travail["jobId"]).encode()) % (2**31)
    commande = [sys.executable, os.path.join(ICI, "generate.py"), "--image", image, "--audio", audio, "--out", sortie,
                "--width", str(int(travail.get("width", 720))), "--height", str(int(travail.get("height", 1280))), "--seed", str(graine)]
    p = subprocess.Popen(commande, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env_sous_processus())

    def lire() -> None:
        assert p.stdout is not None
        for ligne in p.stdout:
            print(ligne, end="", flush=True)
            suivi.ligne(ligne)

    lecteur = threading.Thread(target=lire, daemon=True)
    lecteur.start()
    try:
        code = p.wait(timeout=DELAI_SOUS_PROCESSUS_SEC)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        raise RuntimeError(f"génération tuée après {DELAI_SOUS_PROCESSUS_SEC} s")
    lecteur.join(timeout=10)
    if code != 0 or not os.path.exists(sortie):
        fin = [l for l in suivi.etat()["logTail"].splitlines() if l.startswith("gen ")][-3:]
        raise RuntimeError(f"génération échouée (code {code}) : {' | '.join(fin)[:1500]}")
    return sortie


def faire(cfg: Config, travail: dict) -> None:
    debut = time.monotonic()
    job = travail["jobId"]
    dossier = os.path.join(WS, "jobs", str(job))
    os.makedirs(dossier, exist_ok=True)
    suivi = Suivi()
    arret = threading.Event()

    def nouvelles() -> None:
        while not arret.wait(cfg.heartbeat):
            try:
                appeler(cfg, "/api/workers/runpod/progress", {"jobId": job, "machineId": cfg.machine, **suivi.etat()})
            except Exception as e:
                dire(f"progress impossible : {e}")

    fil = threading.Thread(target=nouvelles, daemon=True)
    fil.start()
    resultat: dict = {"jobId": job, "machineId": cfg.machine}
    try:
        mp4 = generer(cfg, travail, dossier, suivi)
        duree = duree_mp4(mp4)
        deposer(mp4, travail["uploadUrl"])
        resultat.update(ok=True, videoDurationSec=round(duree, 3))
        dire(f"travail {job} réussi ({duree:.1f} s de vidéo)")
    except Exception as e:
        resultat.update(ok=False, error=str(e)[:2000])
        dire(f"travail {job} en échec : {e}")
        traceback.print_exc()
    finally:
        arret.set()
        liberer_comfy()
        shutil.rmtree(dossier, ignore_errors=True)
    resultat["durationMs"] = int((time.monotonic() - debut) * 1000)
    for essai in range(5):
        try:
            appeler(cfg, "/api/workers/runpod/complete", resultat)
            return
        except Exception as e:
            dire(f"complete impossible (essai {essai + 1}/5) : {e}")
            time.sleep(10 * (essai + 1))


def boucle() -> int:
    for v in VARIABLES_INTERDITES:
        if v in os.environ:
            dire(f"{v} présent sur la machine : ignoré (jamais utilisé ni transmis)")
            os.environ.pop(v)
    cfg = Config()
    dire(f"machine {cfg.machine}, serveur {cfg.base}")
    dernier_travail = time.monotonic()
    while True:
        if time.monotonic() - dernier_travail >= cfg.idle:
            dire(f"aucun travail depuis {cfg.idle:.0f} s : arrêt demandé")
            try:
                appeler(cfg, "/api/workers/runpod/terminate", {"machineId": cfg.machine, "reason": "idle"})
                return 0
            except Exception as e:
                dire(f"terminate impossible : {e}")
                return 1
        ram, vram = memoire_libre()
        try:
            texte = appeler(cfg, "/api/workers/runpod/claim", {"machineId": cfg.machine, "freeMemoryBytes": ram, "freeVramBytes": vram})
        except Exception as e:
            dire(f"claim impossible : {e}")
            time.sleep(cfg.poll_vide)
            continue
        if reponse_vide(texte):
            time.sleep(cfg.poll_vide)
            continue
        travail = json.loads(texte)
        dire(f"travail {travail.get('jobId')} reçu")
        faire(cfg, travail)
        dernier_travail = time.monotonic()


if __name__ == "__main__":
    sys.exit(boucle())
