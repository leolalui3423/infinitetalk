"""Ce qui se teste sans carte graphique dans generate.py : fenêtres, mémoire, choix d'attention, graphe, suivi."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import generate as g  # noqa: E402


class Fenetres(unittest.TestCase):
    def test_toujours_81_plus_72k(self):
        for centiemes in range(1, 6001):
            n = g.images_alignees(centiemes / 100)
            self.assertEqual((n - 81) % 72, 0)
            self.assertGreaterEqual(n, round(centiemes / 100 * 25 - 1e-6))  # couvre toute la voix

    def test_le_plus_petit_qui_couvre(self):
        self.assertEqual(g.images_alignees(0.5), 81)
        self.assertEqual(g.images_alignees(81 / 25), 81)  # 3,24 s pile : une seule fenêtre
        self.assertEqual(g.images_alignees(3.25), 153)  # une image de plus : fenêtre suivante
        self.assertEqual(g.images_alignees(153 / 25), 153)
        self.assertEqual(g.images_alignees(40.0), 1017)  # 1000 images -> 81 + 72 x 13
        self.assertEqual(g.images_alignees(50.0), 1305)


class Memoire(unittest.TestCase):
    def test_rife_seulement_si_3_fois_les_images_avec_marge(self):
        n, l, h = 1017, 720, 1280
        besoin = 3 * n * l * h * 3 * 4 * 1.6
        self.assertTrue(g.rife_possible(int(besoin) + 1, n, l, h))
        self.assertFalse(g.rife_possible(int(besoin) - 1, n, l, h))

    def test_attention_et_blockswap(self):
        self.assertEqual(g.attention_pour("12.0"), "sageattn")  # RTX 5090, RTX PRO
        self.assertEqual(g.attention_pour("8.9"), "sdpa")
        self.assertEqual(g.attention_pour(None), "sdpa")
        self.assertEqual(g.blocs_a_echanger(24564), 20)  # carte de 24 Go
        self.assertEqual(g.blocs_a_echanger(32607), 10)  # RTX 5090
        self.assertEqual(g.blocs_a_echanger(None), 10)


class Suivi(unittest.TestCase):
    JOURNAL = (
        "Sampling 1017 frames in 14 windows, at 720x1280 with 4 steps\n"
        "Sampling audio indices 0-81: 100%|##| 4/4\rSampling audio indices 72-153:  50%|#\n"
    )

    def test_images_faites(self):
        self.assertEqual(g.images_faites("", 1017), 0)
        self.assertEqual(g.images_faites(self.JOURNAL, 1017), 72)
        self.assertEqual(g.images_faites(self.JOURNAL + "Comfy-VFI: Loaded and cached model rife49.pth (float32)", 1017), 1017)


class Graphe(unittest.TestCase):
    def options(self, **x):
        o = {"image": "a.png", "audio": "a.mp3", "audio_complete": "a.wav", "largeur": 720, "hauteur": 1280, "images": 1017,
             "attention": "sageattn", "blocs": 10, "rife": True, "seed": 7, "prefixe": "it/x"}
        o.update(x)
        return o

    def test_reglages_fixes(self):
        gr = g.graphe(self.options())
        s = gr["echantillonneur"]["inputs"]
        self.assertEqual((s["steps"], s["scheduler"], s["shift"], s["cfg"]), (4, "euler", 3.0, 1.0))
        self.assertEqual(gr["audio_embeds"]["inputs"]["audio_scale"], 1.0)
        self.assertEqual(gr["audio_embeds"]["inputs"]["num_frames"], 1017)
        self.assertEqual(gr["audio_embeds"]["inputs"]["audio_1"], ["voix_complete", 0])  # voix complétée de silence
        self.assertEqual(gr["image_embeds"]["inputs"]["colormatch"], "mkl")
        self.assertEqual((gr["image_embeds"]["inputs"]["frame_window_size"], gr["image_embeds"]["inputs"]["motion_frame"]), (81, 9))
        self.assertEqual(gr["modele"]["inputs"]["model"], "Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors")
        self.assertIn("lightx2v", gr["lora"]["inputs"]["lora"])
        self.assertEqual(gr["texte"]["inputs"]["positive_prompt"],
                         "a person calmly speaking to the camera, talking naturally to a friend, realistic, highly detailed face, sharp")
        self.assertEqual(gr["video"]["inputs"]["audio"], ["voix", 0])  # vraie voix, vidéo recoupée dessus
        self.assertTrue(gr["video"]["inputs"]["trim_to_audio"])

    def test_jamais_sageattention_3_ni_torch_compile(self):
        texte = repr(g.graphe(self.options()))
        self.assertNotIn("sageattn_3", texte)
        self.assertNotIn("WanVideoTorchCompileSettings", texte)
        self.assertFalse(g.graphe(self.options())["rife"]["inputs"]["torch_compile"])

    def test_rife_x2_a_50_images_par_seconde_ou_rien(self):
        avec = g.graphe(self.options(rife=True))
        self.assertEqual(avec["video"]["inputs"]["images"], ["rife", 0])
        self.assertEqual(avec["video"]["inputs"]["frame_rate"], 50)
        sans = g.graphe(self.options(rife=False))
        self.assertNotIn("rife", sans)
        self.assertEqual(sans["video"]["inputs"]["frame_rate"], 25)

    def test_liens_valides(self):
        gr = g.graphe(self.options())
        for nom, noeud in gr.items():
            for v in noeud["inputs"].values():
                if isinstance(v, list):
                    self.assertIn(v[0], gr, f"{nom} pointe vers un nœud absent : {v[0]}")


if __name__ == "__main__":
    unittest.main()
