#!/usr/bin/env python3
"""Une vidéo InfiniteTalk Single : image + voix -> MP4, par ComfyUI (127.0.0.1:8188).

Usage : generate.py --image photo.png --audio voix.mp3 --out video.mp4 [--width 720 --height 1280] [--seed N]

Graphe : nœuds de kijai/ComfyUI-WanVideoWrapper, d'après son exemple officiel
example_workflows/wanvideo_2_1_14B_I2V_InfiniteTalk_example_03.json (noms d'entrées relus dans le code des
nœuds). Réglages FIXES :
- modèle Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ + LoRA lightx2v ; 4 étapes (moins casse la synchronisation
  des lèvres), scheduler euler, shift 3, cfg 1 (LoRA distillée), audio_scale 1.0 ;
- attention sageattn sur Blackwell (capacité 12.x), sdpa ailleurs ; JAMAIS SageAttention 3 ni torch.compile ;
- blockswap 10 (20 si la carte a 24 Go ou moins) ; colormatch mkl entre fenêtres ;
- fenêtres de 81 images, 9 de recouvrement : nombre d'images = 81 + 72k (25 images/s), audio complété de
  silence jusque-là (sinon les lèvres décrochent à la fin) ; la vidéo finale est recoupée à la vraie voix ;
- RIFE x2 (25 -> 50 images/s) seulement si la mémoire libre couvre 3 fois les images (marge 1,6) ; si le
  moteur tombe pendant l'interpolation, le même travail est rejoué sans elle.

Sorties sur stdout (lues par worker.py) :
  « gen PROGRESSION images=<faites>/<total> » toutes les 30 s ; « gen DONE in Xs -> <chemin> » à la fin.
Codes de sortie : 0 réussi, 2 erreur, 3 refus (mémoire sous le plancher, en moins de 10 s).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

COMFY = os.environ.get("IT_COMFY_URL", "http://127.0.0.1:8188")
WS = os.environ.get("IT_WORKSPACE", "/workspace")
COMFY_DIR = os.path.join(WS, "ComfyUI")
COMFY_LOG = os.path.join(WS, "logs", "comfyui.log")
SETUP = os.environ.get("IT_SETUP", "/opt/infinitetalk/scripts/setup-prod.sh")

IPS = 25  # images par seconde du modèle
FENETRE = 81  # images par fenêtre
RECOUVREMENT = 9  # images reprises de la fenêtre précédente
PAS = FENETRE - RECOUVREMENT  # 72

ATTENTE_COMFY_SEC = 5400  # < 7 200 s, délai du worker avant de tuer ce processus
INTERVALLE_PROGRESSION_SEC = 30
# Plancher PHYSIQUE de mémoire vive : avec le blockswap, les blocs du modèle 14B fp8 (16,6 Go), InfiniteTalk
# (2,7 Go), clip_vision et les images vivent en mémoire vive. En dessous, la génération ne tient pas.
PLANCHER_RAM_OCTETS = int(float(os.environ.get("IT_PLANCHER_RAM_GO", "32")) * 1e9)
FACTEUR_RIFE = 3  # RIFE garde les images d'entrée, de sortie et ses tampons
MARGE_RIFE = 1.6

PROMPT = "a person calmly speaking to the camera, talking naturally to a friend, realistic, highly detailed face, sharp"
NEGATIF = (
    "bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, "
    "worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn "
    "faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in "
    "the background, walking backwards"
)


def dire(message: str) -> None:
    print(f"gen {message}", flush=True)


# ------------------------------------------------------------------------------------------------------
# Fonctions pures (testées dans tests/)
# ------------------------------------------------------------------------------------------------------
def images_alignees(duree_sec: float) -> int:
    """Plus petit 81 + 72k qui couvre la voix (25 images/s)."""
    besoin = max(1, math.ceil(duree_sec * IPS - 1e-9))
    if besoin <= FENETRE:
        return FENETRE
    return FENETRE + PAS * math.ceil((besoin - FENETRE) / PAS)


def octets_images(n: int, largeur: int, hauteur: int) -> int:
    """Taille des images en mémoire (tenseur IMAGE de ComfyUI : float32, 3 canaux)."""
    return n * largeur * hauteur * 3 * 4


def rife_possible(libre: int, n: int, largeur: int, hauteur: int) -> bool:
    return libre >= FACTEUR_RIFE * octets_images(n, largeur, hauteur) * MARGE_RIFE


def attention_pour(capacite: str | None) -> str:
    """sageattn sur Blackwell grand public / RTX PRO (capacité 12.x, celle compilée dans l'image), sinon sdpa."""
    return "sageattn" if capacite and capacite.split(".")[0] == "12" else "sdpa"


def blocs_a_echanger(vram_mio: int | None) -> int:
    return 20 if vram_mio is not None and vram_mio <= 24 * 1024 + 512 else 10


RE_TOTAL = re.compile(r"Sampling (\d+) frames in (\d+) windows")
RE_FENETRE = re.compile(r"Sampling audio indices (\d+)-(\d+)")


def interpolation_commencee(journal: str) -> bool:
    """Le nœud RIFE (ComfyUI-Frame-Interpolation) écrit « Comfy-VFI: … » en chargeant son modèle."""
    return "Comfy-VFI:" in journal


def images_faites(journal: str, total: int) -> int:
    """Images terminées d'après le journal de ComfyUI : début de la fenêtre en cours (0 avant la 1re), toutes
    une fois l'interpolation commencée (l'échantillonnage est alors fini)."""
    if interpolation_commencee(journal):
        return total
    debuts = [int(m.group(1)) for m in RE_FENETRE.finditer(journal)]
    return min(total, max(debuts)) if debuts else 0


def graphe(o: dict) -> dict:
    """Le graphe ComfyUI (format API). o : image, audio, audio_complete, largeur, hauteur, images, attention,
    blocs, rife, seed, prefixe."""
    g: dict = {
        "image": {"class_type": "LoadImage", "inputs": {"image": o["image"]}},
        "voix": {"class_type": "LoadAudio", "inputs": {"audio": o["audio"]}},
        "voix_complete": {"class_type": "LoadAudio", "inputs": {"audio": o["audio_complete"]}},
        "redim": {
            "class_type": "ImageResizeKJv2",
            "inputs": {"image": ["image", 0], "width": o["largeur"], "height": o["hauteur"], "upscale_method": "lanczos",
                       "keep_proportion": "crop", "pad_color": "0, 0, 0", "crop_position": "center", "divisible_by": 16, "device": "cpu"},
        },
        "clip": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "clip_vision_h.safetensors"}},
        "clip_embeds": {
            "class_type": "WanVideoClipVisionEncode",
            "inputs": {"clip_vision": ["clip", 0], "image_1": ["redim", 0], "strength_1": 1.0, "strength_2": 1.0, "crop": "center",
                       "combine_embeds": "average", "force_offload": True, "tiles": 0, "ratio": 0.5},
        },
        "vae": {"class_type": "WanVideoVAELoader", "inputs": {"model_name": "Wan2_1_VAE_bf16.safetensors", "precision": "bf16"}},
        "blockswap": {
            "class_type": "WanVideoBlockSwap",
            "inputs": {"blocks_to_swap": o["blocs"], "offload_img_emb": False, "offload_txt_emb": False, "use_non_blocking": True,
                       "vace_blocks_to_swap": 0, "prefetch_blocks": 1, "block_swap_debug": False},
        },
        "lora": {
            "class_type": "WanVideoLoraSelect",
            "inputs": {"lora": "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors", "strength": 1.0, "low_mem_load": False, "merge_loras": False},
        },
        "infinitetalk": {"class_type": "MultiTalkModelLoader", "inputs": {"model": "InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors"}},
        "modele": {
            "class_type": "WanVideoModelLoader",
            "inputs": {"model": "Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors", "base_precision": "bf16", "quantization": "fp8_e4m3fn_scaled",
                       "load_device": "offload_device", "attention_mode": o["attention"], "block_swap_args": ["blockswap", 0], "lora": ["lora", 0],
                       "multitalk_model": ["infinitetalk", 0], "rms_norm_function": "default"},
        },
        "texte": {
            "class_type": "WanVideoTextEncodeCached",
            "inputs": {"model_name": "umt5-xxl-enc-bf16.safetensors", "precision": "bf16", "positive_prompt": PROMPT, "negative_prompt": NEGATIF,
                       "quantization": "disabled", "use_disk_cache": True, "device": "gpu"},
        },
        "wav2vec": {"class_type": "Wav2VecModelLoader", "inputs": {"model": "wav2vec2-chinese-base_fp16.safetensors", "base_precision": "fp16", "load_device": "main_device"}},
        "audio_embeds": {
            "class_type": "MultiTalkWav2VecEmbeds",
            "inputs": {"wav2vec_model": ["wav2vec", 0], "audio_1": ["voix_complete", 0], "normalize_loudness": True, "num_frames": o["images"], "fps": float(IPS),
                       "audio_scale": 1.0, "audio_cfg_scale": 1.0, "multi_audio_type": "para"},
        },
        "image_embeds": {
            "class_type": "WanVideoImageToVideoMultiTalk",
            "inputs": {"vae": ["vae", 0], "width": o["largeur"], "height": o["hauteur"], "frame_window_size": FENETRE, "motion_frame": RECOUVREMENT,
                       "force_offload": False, "colormatch": "mkl", "start_image": ["redim", 0], "tiled_vae": False, "clip_embeds": ["clip_embeds", 0],
                       "mode": "infinitetalk", "output_path": ""},
        },
        "echantillonneur": {
            "class_type": "WanVideoSampler",
            "inputs": {"model": ["modele", 0], "image_embeds": ["image_embeds", 0], "steps": 4, "cfg": 1.0, "shift": 3.0, "seed": o["seed"],
                       "force_offload": True, "scheduler": "euler", "riflex_freq_index": 0, "text_embeds": ["texte", 0], "denoise_strength": 1.0,
                       "batched_cfg": False, "rope_function": "comfy", "multitalk_embeds": ["audio_embeds", 0], "start_step": 0, "end_step": -1,
                       "add_noise_to_samples": False},
        },
        "images": {"class_type": "WanVideoPassImagesFromSamples", "inputs": {"samples": ["echantillonneur", 0]}},
    }
    images = ["images", 0]
    ips = IPS
    if o["rife"]:
        g["rife"] = {
            "class_type": "RIFE VFI",
            "inputs": {"ckpt_name": "rife49.pth", "frames": images, "clear_cache_after_n_frames": 10, "multiplier": 2, "fast_mode": True,
                       "ensemble": True, "scale_factor": 1.0, "dtype": "float32", "torch_compile": False, "batch_size": 1},
        }
        images = ["rife", 0]
        ips = IPS * 2
    g["video"] = {
        "class_type": "VHS_VideoCombine",
        # La vraie voix (sans le silence ajouté) et trim_to_audio : la vidéo s'arrête avec la voix.
        "inputs": {"images": images, "audio": ["voix", 0], "frame_rate": ips, "loop_count": 0, "filename_prefix": o["prefixe"],
                   "format": "video/h264-mp4", "pix_fmt": "yuv420p", "crf": 19, "save_metadata": False, "trim_to_audio": True,
                   "pingpong": False, "save_output": True},
    }
    return g


# ------------------------------------------------------------------------------------------------------
# Machine
# ------------------------------------------------------------------------------------------------------
def memoire_libre() -> int:
    """Mémoire vive disponible (la plus petite de /proc/meminfo et de la limite du conteneur)."""
    libre = None
    try:
        with open("/proc/meminfo") as f:
            for ligne in f:
                if ligne.startswith("MemAvailable:"):
                    libre = int(ligne.split()[1]) * 1024
    except OSError:
        pass
    try:
        with open("/sys/fs/cgroup/memory.max") as f:
            maxi = f.read().strip()
        with open("/sys/fs/cgroup/memory.current") as f:
            courant = int(f.read().strip())
        if maxi != "max":
            reste = int(maxi) - courant
            libre = reste if libre is None else min(libre, reste)
    except (OSError, ValueError):
        pass
    return libre or 0


def carte() -> tuple[str | None, int | None]:
    """(capacité de calcul, mémoire en Mio) de la 1re carte, par nvidia-smi."""
    try:
        sortie = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap,memory.total", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        cap, mem = [x.strip() for x in sortie.split(",")]
        return cap, int(float(mem))
    except Exception:
        return None, None


def duree_audio(chemin: str) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", chemin],
                       capture_output=True, text=True, timeout=60, check=True)
    return float(r.stdout.strip())


def completer_de_silence(source: str, cible: str, duree_sec: float) -> None:
    """Voix en WAV mono 16 kHz complétée de silence jusqu'à duree_sec (fin de la dernière fenêtre)."""
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", source, "-af", f"apad=whole_dur={duree_sec:.3f}", "-ac", "1", "-ar", "16000", cible],
                   check=True, timeout=120)


def http(methode: str, chemin: str, corps: dict | None = None, delai: float = 30) -> dict:
    donnees = json.dumps(corps).encode() if corps is not None else None
    req = urllib.request.Request(COMFY + chemin, data=donnees, method=methode, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=delai) as r:
        texte = r.read().decode() or "{}"
    return json.loads(texte)


def comfy_repond() -> bool:
    try:
        http("GET", "/system_stats", delai=5)
        return True
    except Exception:
        return False


class MoteurTombe(Exception):
    """ComfyUI ne répond plus (processus mort)."""

    def __init__(self, message: str, en_interpolation: bool = False):
        super().__init__(message)
        self.en_interpolation = en_interpolation


class EchecExecution(Exception):
    def __init__(self, message: str, noeud: str | None):
        super().__init__(message)
        self.noeud = noeud


def taille_journal() -> int:
    try:
        return os.path.getsize(COMFY_LOG)
    except OSError:
        return 0


def lire_journal(depuis: int) -> str:
    try:
        with open(COMFY_LOG, "rb") as f:
            f.seek(depuis)
            return f.read().decode("utf8", errors="replace")
    except OSError:
        return ""


def executer(g: dict, total: int, echeance: float) -> tuple[str, bool]:
    """Soumet le graphe, attend la fin ; rend (chemin du MP4, échantillonnage terminé)."""
    debut_journal = taille_journal()
    arret = threading.Event()
    etat = {"faites": 0}

    def progression() -> None:
        while not arret.wait(INTERVALLE_PROGRESSION_SEC):
            etat["faites"] = images_faites(lire_journal(debut_journal), total)
            dire(f"PROGRESSION images={etat['faites']}/{total}")

    fil = threading.Thread(target=progression, daemon=True)
    fil.start()
    try:
        try:
            pid = http("POST", "/prompt", {"prompt": g, "client_id": str(uuid.uuid4())})["prompt_id"]
        except urllib.error.HTTPError as e:
            raise EchecExecution(f"graphe refusé par ComfyUI : {e.read().decode(errors='replace')[:1500]}", None)
        except (urllib.error.URLError, OSError) as e:
            raise MoteurTombe(str(e))
        while True:
            if time.time() > echeance:
                try:
                    http("POST", "/interrupt", {})
                    http("POST", "/queue", {"clear": True})
                except Exception:
                    pass
                raise EchecExecution(f"délai dépassé ({ATTENTE_COMFY_SEC} s)", None)
            time.sleep(5)
            try:
                h = http("GET", f"/history/{pid}").get(pid)
            except (urllib.error.URLError, OSError):
                if not comfy_repond():
                    journal = lire_journal(debut_journal)
                    raise MoteurTombe(f"ComfyUI ne répond plus ({images_faites(journal, total)}/{total} images)", interpolation_commencee(journal))
                continue
            if not h:
                continue
            statut = h.get("status", {})
            if statut.get("status_str") == "error":
                noeud, message = None, "erreur inconnue"
                for nom, detail in statut.get("messages", []):
                    if nom == "execution_error":
                        noeud = detail.get("node_type")
                        message = f"{noeud} : {detail.get('exception_type')} : {detail.get('exception_message', '')[:600]}"
                        pile = [l.strip() for l in "".join(detail.get("traceback") or []).splitlines() if l.strip()]
                        if pile:
                            message += " | pile : " + " / ".join(pile[-6:])[:900]
                raise EchecExecution(message, noeud)
            if statut.get("completed"):
                for sortie in h.get("outputs", {}).values():
                    for f in sortie.get("gifs", []):
                        chemin = f.get("fullpath") or os.path.join(COMFY_DIR, "output", f.get("subfolder", ""), f["filename"])
                        if chemin.endswith(".mp4") and os.path.exists(chemin):
                            return chemin, True
                raise EchecExecution("ComfyUI a fini sans rendre de MP4", None)
    finally:
        arret.set()
        dire(f"PROGRESSION images={images_faites(lire_journal(debut_journal), total)}/{total}")


def relancer_comfy() -> None:
    dire("ComfyUI est tombé : redémarrage")
    subprocess.run(["bash", SETUP], check=True, timeout=1200)


def principal() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("--image", required=True)
    a.add_argument("--audio", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--width", type=int, default=720)
    a.add_argument("--height", type=int, default=1280)
    a.add_argument("--seed", type=int, default=42)
    args = a.parse_args()
    debut = time.time()

    # Refus rapide (moins de 10 s) si la machine n'a pas la mémoire physique nécessaire.
    libre = memoire_libre()
    if libre < PLANCHER_RAM_OCTETS:
        dire(f"REFUS mémoire libre {libre / 1e9:.1f} Go < plancher {PLANCHER_RAM_OCTETS / 1e9:.0f} Go")
        return 3

    capacite, vram = carte()
    duree = duree_audio(args.audio)
    total = images_alignees(duree)
    rife = rife_possible(libre, total, args.width, args.height)
    dire(f"voix {duree:.2f} s -> {total} images ({(total - FENETRE) // PAS + 1} fenêtres) ; carte {capacite} {vram} Mio ; "
         f"attention {attention_pour(capacite)} ; blockswap {blocs_a_echanger(vram)} ; RIFE {'oui' if rife else 'non'} "
         f"(mémoire libre {libre / 1e9:.1f} Go)")

    travail = uuid.uuid4().hex[:12]
    entree = os.path.join(COMFY_DIR, "input")
    os.makedirs(entree, exist_ok=True)
    ext = os.path.splitext(args.image)[1] or ".png"
    nom_image, nom_audio, nom_complet = f"it_{travail}{ext}", f"it_{travail}_voix{os.path.splitext(args.audio)[1] or '.mp3'}", f"it_{travail}_complete.wav"
    shutil.copyfile(args.image, os.path.join(entree, nom_image))
    shutil.copyfile(args.audio, os.path.join(entree, nom_audio))
    completer_de_silence(args.audio, os.path.join(entree, nom_complet), total / IPS)

    echeance = debut + ATTENTE_COMFY_SEC
    options = {"image": nom_image, "audio": nom_audio, "audio_complete": nom_complet, "largeur": args.width, "hauteur": args.height,
               "images": total, "attention": attention_pour(capacite), "blocs": blocs_a_echanger(vram), "rife": rife,
               "seed": args.seed, "prefixe": f"it/{travail}"}
    try:
        try:
            mp4, _ = executer(graphe(options), total, echeance)
        except (MoteurTombe, EchecExecution) as e:
            pendant_interpolation = options["rife"] and (
                (isinstance(e, EchecExecution) and e.noeud == "RIFE VFI")
                or (isinstance(e, MoteurTombe) and e.en_interpolation)
            )
            if not pendant_interpolation:
                raise
            dire(f"le moteur est tombé pendant l'interpolation ({e}) : même travail rejoué SANS RIFE")
            if isinstance(e, MoteurTombe) or not comfy_repond():
                relancer_comfy()
            options["rife"] = False
            options["prefixe"] = f"it/{travail}_sans_rife"
            mp4, _ = executer(graphe(options), total, echeance)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        shutil.move(mp4, args.out)
    except (MoteurTombe, EchecExecution) as e:
        dire(f"ERREUR {e}")
        return 2
    finally:
        for nom in (nom_image, nom_audio, nom_complet):
            try:
                os.remove(os.path.join(entree, nom))
            except OSError:
                pass
    dire(f"DONE in {time.time() - debut:.0f}s -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(principal())
